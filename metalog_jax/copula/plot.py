# Copyright: Travis Jefferies 2026
"""Validated plot requests and the entry points of the copula's plots.

``MetalogCopula.plot`` and ``ConditionalMetalogCopula.plot`` import this
module when they are called, so importing ``metalog_jax.copula`` doesn't load
it, and delegate to ``plot_model`` and ``plot_scenario``.

A plot is a host-side operation on one concrete model or scenario. Each entry
point turns its arguments into one immutable ``PlotRequest`` before anything is
computed for the figure, hands the request to the builder of the requested
view, and only when the whole figure exists calls ``fig.show()`` and returns
it. A rejected request displays nothing and returns no figure.

The arguments are checked in this order: concreteness (no leaf is a JAX
tracer), the plot type, the scale, the batch shape, the marginals' fits, the
variables, the labels, the resolution, the sampling settings, the data, and
last the arguments that don't apply to the requested view. The first failure
raises. The order is this module's own and may change: when a call breaks
several rules, which one the error names isn't promised.

Each rule has its own small function. Checks of types, lengths and shapes
raise ``ValueError`` directly. Checks of array values (that the data are
finite, and that a batch of scenarios has one parent model) go through
``assert_condition`` with ``ValueError``. The sampling settings are checked by
the model's or the scenario's own sampling operation, which is called with
them once, so its rules aren't copied here; its error is raised as a
``ValueError`` carrying its message. That call is made only for settings the
caller gave with the samples view, and its samples aren't kept.

An argument that applies only to some views (``resolution``, ``rv_params``,
``data``, ``scenario_labels``) defaults to None, so that giving it where it
doesn't apply is told from leaving it out, and is rejected.

A view is plugged in by adding its builder to ``_MODEL_VIEWS`` or
``_SCENARIO_VIEWS`` under its plot type. A builder takes the model or the
scenario and the request and returns the finished figure. A plot type with no
builder raises ``NotImplementedError`` naming the view, after the request has
passed every check.

A builder computes with the model's own operations and the kernels of
``metalog_jax.copula._plot_kernels`` and ``metalog_jax.copula._bivariate_t``, and hands NumPy arrays to
``metalog_jax.copula._figures``, which draws them. The curve of a variable's
diagonal panel depends on the scale. On the variables' own scales it is the
marginal's quantile and density at ``_PlotCurve.CURVE_POINTS`` probabilities
across ``_PlotCurve.WINDOW``. On the copula scale it is the copula's
one-variable margin, which ``_COPULA_MARGIN_CURVES`` holds by family: the
Student-t copula's is uniform, and the empirical beta copula's follows its
ranks, so it is drawn as the average density over each step between grid lines.
Data overlaid on a joint model's samples view is drawn as given on the
variables' own scales, and on the copula scale as its average ranks within
each column divided by one more than its row count, from the copula's own rank
code.

The density, cumulative and survival views share one builder. Every pair's
probabilities are computed once, on the copula scale, at grid lines equally
spaced in probability across ``_PlotCurve.WINDOW``: ``_PAIR_GRIDS`` holds the
computation by family. On the variables' own scales the same numbers are drawn
at each marginal's quantiles of those lines, because a pair's cumulative
probability at two quantiles is the copula's at their probabilities. A density
cell is its probability divided by its area on the scale drawn.
``_GRID_VIEW_PARTS`` holds, by plot type, which numbers a pair panel and a
diagonal panel show. The dependence view reads ``_DEPENDENCE_VALUES`` by
family. The plotted columns are always chosen on the host or passed as traced
values, so a new selection compiles nothing.

A scenario's density, cumulative and survival views share one builder too,
which ``_SCENARIO_VIEW_PARTS`` parts by plot type. A variable's conditional
curve is the scenario's quantiles at the curve's probabilities, from one call
of ``scenario.ppf`` for every variable. Its cumulative heights are those
probabilities, its survival heights one minus them, and its densities the
scenario's own conditional density kernel plus the marginal's log density at
the same logits. The marks come from the scenario's stored conditions. A batch
of scenarios is split on the host, each leaf indexed with NumPy, and each
scenario is drawn by the path of a single one, so a new number of scenarios
compiles nothing. A scenario's samples view draws its plotted variables that
aren't ``EQUAL``, from the scenario's own samples, with their conditional
densities on the diagonal.

Classes:
    PlotRequest: The validated arguments of one plot.

Functions:
    plot_model: Validate, build, show and return a joint model's figure.
    plot_scenario: Validate, build, show and return a scenario's figure.
    _check_concrete: Reject a call inside a JAX transform (private).
    _plot_type: The copula plot type of a member of either enum (private).
    _check_scale: Reject a scale that isn't a member (private).
    _check_single_fit: Reject a batch of fits (private).
    _is_constant_along_leading_axis: Whether a leaf repeats one value (private).
    _scenario_count: The number of scenarios of a batch, None for one (private).
    _check_scenario_batch: Check a batch's size and its plot type (private).
    _member: One member of a batch, taken on the host (private).
    _first_member: The first member of a batch (private).
    _check_fitted: Check each marginal's fit by its own check (private).
    _as_tuple: A sequence argument as a tuple (private).
    _is_position: Whether a value is a column position (private).
    _variables: The plotted column positions (private).
    _check_pair_grid_size: Check the number of variables of a pair grid (private).
    _check_variable_count: Check a joint view's number of variables (private).
    _check_free_variables: Check a scenario's samples view has variables (private).
    _strings: A sequence of strings of a given length (private).
    _labels: The plotted variables' labels (private).
    _scenario_labels: The scenarios' names (private).
    _resolution: The resolution of a pair panel (private).
    _check_sampler_accepts: Run the sampling operation's own checks (private).
    _sampling_settings: The sampling settings of the samples view (private).
    _data: The data to overlay, as a finite float64 array (private).
    _check_applies: Reject an argument its view doesn't take (private).
    _check_not_taken: Reject an argument a scenario's plot doesn't take (private).
    _check_scenario_view: Reject the views a scenario doesn't have (private).
    _curve_probabilities: The probabilities along a curve (private).
    _grid_lines: The grid lines of a resolution, on the copula scale (private).
    _columns: The plotted variables' columns of an array, on the host (private).
    _marginal_curves: Each marginal's quantile and density curve (private).
    _uniform_margin_curves: The uniform margin's density curve (private).
    _empirical_beta_margin_curves: The rank margin's step curve (private).
    _diagonal_curves: The diagonal panels' curves on a scale (private).
    _copula_scale_data: The data's average ranks over n + 1 (private).
    _overlay: The data to overlay, on the scale drawn (private).
    _samples_view: The samples view of a joint model (private).
    _scaled_lines: Each variable's grid lines on the scale drawn (private).
    _empirical_beta_pair_grid: Every pair's grid from the ranks (private).
    _comonotone_surfaces: The grid of a variable with itself (private).
    _student_t_pair_grid: Every pair's grid from the correlation (private).
    _cell_densities: Each cell's probability over its area (private).
    _cumulative_values: The cumulative value at each grid point (private).
    _survival_values: The survival value at each grid point (private).
    _density_diagonal: Each variable's density curve (private).
    _cumulative_diagonal: Each variable's cumulative curve (private).
    _survival_diagonal: Each variable's survival curve (private).
    _grid_view: The density, cumulative or survival view (private).
    _empirical_beta_tau: Kendall's tau-b of the plotted rank columns (private).
    _student_t_tau: Kendall's tau the stored correlation implies (private).
    _dependence_view: The dependence view of a joint model (private).
    _scenario_members: The scenarios of a batch, taken on the host (private).
    _conditional_quantiles: Every variable's conditional quantiles (private).
    _conditional_densities: Each variable's conditional density (private).
    _conditional_density_curves: Each variable's density curve (private).
    _conditional_cumulative_curves: Each variable's cumulative curve (private).
    _conditional_survival_curves: Each variable's survival curve (private).
    _density_heights: The densities of curves (private).
    _cumulative_heights: The cumulative probabilities along curves (private).
    _survival_heights: The survival probabilities along curves (private).
    _stored_conditions: A scenario's conditions on the plotted variables (private).
    _legend_names: The scenarios' legend names (private).
    _scenario_curve_view: A scenario's density, cumulative or survival view (private).
    _fixed_variables: Every EQUAL variable with its label and value (private).
    _scenario_samples_view: The samples view of a scenario (private).
    _show_view: Build the requested view, show it and return it (private).

Example:
    >>> from metalog_jax.base.enums import MetalogPlotOptions
    >>> _plot_type(MetalogPlotOptions.CDF)
    <CopulaPlotOptions.CDF: 2>
    >>> _variables(3, None), _variables(3, [2, 0])
    ((0, 1, 2), (2, 0))

See Also:
    metalog_jax.copula._figures: Draws the arrays the builders compute.
    metalog_jax.copula._plot_kernels: The pair grids, margins and dependence values.
    metalog_jax.copula._bivariate_t: A Student-t pair's grid.
    metalog_jax.copula.base: The models whose ``plot`` methods call this module.
    metalog_jax.copula.enums: The plot enums, with every limit and default used.
    metalog_jax.utils: assert_condition, which the value checks go through.
"""

from collections.abc import Callable, Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from flax import struct
from jax.typing import ArrayLike

from metalog_jax.base.enums import MetalogPlotOptions
from metalog_jax.base.parameters import MetalogRandomVariableParameters
from metalog_jax.copula import _figures
from metalog_jax.copula._bivariate_t import bivariate_t_grid
from metalog_jax.copula._plot_kernels import (
    empirical_beta_dependence,
    empirical_beta_margin,
    empirical_beta_pair_grid,
    student_t_dependence,
)
from metalog_jax.copula._ranks import average_ranks, padded_row_count
from metalog_jax.copula.base import (
    ConditionalMetalogCopula,
    MetalogCopula,
    _is_traced,
)
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
    _PlotCurve,
    _PlotPairGrid,
    _PlotResolution,
    _PlotSampling,
    _PlotScenarios,
)
from metalog_jax.copula.student_t import StudentTMetalogCopula
from metalog_jax.utils import JaxUniformDistributionParameters, assert_condition

# A pair panel shows two variables, so a pair grid and the dependence view each
# need at least this many.
_MIN_PAIR_VARIABLES = 2
# A scenario's samples view draws a single panel for one variable that isn't
# EQUAL, so it needs at least this many.
_MIN_FREE_VARIABLES = 1
# The axes of a scenario's ``modes``: (d,) for one scenario, (K, d) for a batch.
_SCENARIO_NDIM = 1
_SCENARIO_BATCH_NDIM = 2
# The axes of the data to overlay: (n, d).
_DATA_NDIM = 2

# The views whose pair panels are drawn on a grid, which ``resolution`` sets.
_GRID_VIEWS = (CopulaPlotOptions.PDF, CopulaPlotOptions.CDF, CopulaPlotOptions.SF)
# The views that draw samples, which ``rv_params`` and ``data`` apply to.
_SAMPLE_VIEWS = (CopulaPlotOptions.SAMPLES,)

_NOT_CONCRETE = (
    "plot needs concrete values: it can't be called inside jax.jit, jax.vmap, "
    "jax.grad or another JAX transform"
)
_BATCH_OF_FITS = (
    "plot takes one model, not a batch of fits: plot one model of the batch, "
    "for example jax.tree.map(lambda leaf: leaf[0], model)"
)
_PAIR_GRID_SIZE = (
    "A pair grid shows from {fewest} to {most} variables, got {count}: choose "
    "them with variables, or plot CopulaPlotOptions.DEPENDENCE, which shows "
    "every variable"
)

# What the two kinds of subject are called in the error of a view not built.
_MODEL_KIND = "a joint model"
_SCENARIO_KIND = "a scenario"


@struct.dataclass
class PlotRequest:
    """The validated arguments of one plot of a model or a scenario.

    Built on the host from concrete values by ``plot_model`` and
    ``plot_scenario``, after every check has passed, and read by the view
    builders. No field is a pytree leaf: the request never enters a JAX
    transform.

    Attributes:
        option: The plot type. A ``MetalogPlotOptions`` member has been
            converted to the member of the same name. Static.
        scale: The scale the figure is drawn on; ``DATA`` for a scenario.
            Static.
        variables: The plotted column positions, distinct, each from 0 to
            d - 1, in the order given; every column by default. Static.
        labels: One label per plotted variable, in the order of ``variables``;
            ``column {position} (ID {variable_id})`` by default. Static.
        resolution: The cells along each axis of a pair panel, from
            ``_PlotResolution.MIN_RESOLUTION`` to ``MAX_RESOLUTION``;
            ``_PlotResolution.RESOLUTION`` when none was given. Static.
        rv_params: The sampling settings of the samples view; the seed
            ``_PlotSampling.SEED`` of the JAX random source and
            ``_PlotSampling.SAMPLE_SIZE`` samples when none were given. Static.
        data: The (n, d) finite float64 data to overlay on a joint model's
            samples, a copy of what was given, or None. Static.
        scenario_labels: One name per scenario, ``scenario {position}``
            counted from 0 by default: one name for a single scenario, K for a
            batch of K, and empty for a joint model. Static.

    Example:
        >>> from metalog_jax.utils import JaxUniformDistributionParameters
        >>> request = PlotRequest(
        ...     option=CopulaPlotOptions.DEPENDENCE,
        ...     scale=CopulaPlotScale.DATA,
        ...     variables=(0, 2),
        ...     labels=("column 0 (ID 101)", "column 2 (ID 330)"),
        ...     resolution=32,
        ...     rv_params=MetalogRandomVariableParameters(
        ...         prng_params=JaxUniformDistributionParameters(seed=0), size=2000
        ...     ),
        ...     data=None,
        ...     scenario_labels=(),
        ... )
        >>> request.option.name, request.variables
        ('DEPENDENCE', (0, 2))
    """

    option: CopulaPlotOptions = struct.field(pytree_node=False)
    scale: CopulaPlotScale = struct.field(pytree_node=False)
    variables: tuple[int, ...] = struct.field(pytree_node=False)
    labels: tuple[str, ...] = struct.field(pytree_node=False)
    resolution: int = struct.field(pytree_node=False)
    rv_params: MetalogRandomVariableParameters = struct.field(pytree_node=False)
    data: np.ndarray | None = struct.field(pytree_node=False)
    scenario_labels: tuple[str, ...] = struct.field(pytree_node=False)


def _check_concrete(*trees: object) -> None:
    """Reject a call made inside a JAX transform.

    Args:
        *trees: The pytrees the plot reads: the model or scenario, and the data.

    Raises:
        ValueError: If any leaf is a JAX tracer.

    Example:
        >>> import jax.numpy as jnp
        >>> _check_concrete(jnp.zeros(2))  # No error
    """
    if _is_traced(*trees):
        raise ValueError(_NOT_CONCRETE)


def _plot_type(plot_option: object) -> CopulaPlotOptions:
    """Return the copula plot type of a member of either plot-type enum.

    Args:
        plot_option: A ``CopulaPlotOptions`` or ``MetalogPlotOptions`` member.

    Returns:
        CopulaPlotOptions: The member itself, or the member with the integer
        value of the single metalog's plot type.

    Raises:
        ValueError: If ``plot_option`` is a member of neither enum, even when
            it equals a member's value.

    Example:
        >>> _plot_type(MetalogPlotOptions.SF)
        <CopulaPlotOptions.SF: 3>
        >>> _plot_type(3)
        Traceback (most recent call last):
            ...
        ValueError: plot_option must be a member of CopulaPlotOptions or \
MetalogPlotOptions, got 3
    """
    if isinstance(plot_option, CopulaPlotOptions):
        return plot_option
    if isinstance(plot_option, MetalogPlotOptions):
        return CopulaPlotOptions.from_value(int(plot_option))
    raise ValueError(
        "plot_option must be a member of CopulaPlotOptions or "
        f"MetalogPlotOptions, got {plot_option!r}"
    )


def _check_scale(scale: object) -> None:
    """Reject a scale that isn't a ``CopulaPlotScale`` member.

    Args:
        scale: The ``scale`` argument.

    Raises:
        ValueError: If ``scale`` isn't a member, even when it equals a
            member's value.

    Example:
        >>> _check_scale(CopulaPlotScale.COPULA)  # No error
    """
    if not isinstance(scale, CopulaPlotScale):
        raise ValueError(f"scale must be a member of CopulaPlotScale, got {scale!r}")


def _check_single_fit(model: MetalogCopula) -> None:
    """Reject a batched model, which holds several fits.

    Args:
        model: The model, or a scenario's parent.

    Raises:
        ValueError: If the model has a batch axis, saying to plot one model of
            the batch.
    """
    if model._fit_batch_shape():
        raise ValueError(_BATCH_OF_FITS)


def _is_constant_along_leading_axis(leaf: object) -> bool:
    """Return whether an array holds one value repeated along its leading axis.

    NaNs in the same place count as equal.

    Args:
        leaf: A concrete array.

    Returns:
        bool: True when every slice along the leading axis equals the first;
        False for a scalar, which has no leading axis.

    Example:
        >>> _is_constant_along_leading_axis(np.asarray([[1.0, 2.0], [1.0, 2.0]]))
        True
        >>> _is_constant_along_leading_axis(np.asarray([[1.0, 2.0], [1.0, 3.0]]))
        False
    """
    values = np.asarray(leaf)
    if values.ndim == 0:
        return False
    first = np.broadcast_to(values[:1], values.shape)
    return bool(np.array_equal(values, first, equal_nan=True))


def _scenario_count(scenario: ConditionalMetalogCopula) -> int | None:
    """Return the number of scenarios of a batch, or None for a single scenario.

    A batch of K scenarios of one model and a scenario of a batched model both
    have a leading axis on every leaf. They are told apart by the parent: in a
    batch of scenarios every leaf of the parent repeats one model along that
    axis.

    Args:
        scenario: The concrete scenario or batch.

    Returns:
        int | None: K for (K, d) conditions of one model, None for one (d,)
        condition.

    Raises:
        ValueError: If the parent models differ along the leading axis, or the
            parent is itself a batch of fits, saying to plot one model of the
            batch.
    """  # noqa: DOC502 -- assert_condition and _check_single_fit raise it
    shape = np.shape(scenario.modes)
    if len(shape) == _SCENARIO_NDIM:
        _check_single_fit(scenario.parent)
        return None
    one_parent = len(shape) == _SCENARIO_BATCH_NDIM and all(
        _is_constant_along_leading_axis(leaf)
        for leaf in jax.tree.leaves(scenario.parent)
    )
    assert_condition(one_parent, _BATCH_OF_FITS, error=ValueError)
    return shape[0]


def _check_scenario_batch(count: int | None, plot_type: CopulaPlotOptions) -> None:
    """Check a batch of scenarios' size, and that its view takes a batch.

    Args:
        count: The number of scenarios of the batch, or None for one scenario.
        plot_type: The plot type.

    Raises:
        ValueError: If the batch is empty or has more than
            ``_PlotScenarios.MAX_SCENARIOS`` scenarios, or the plot type is
            ``SAMPLES``.

    Example:
        >>> _check_scenario_batch(3, CopulaPlotOptions.CDF)  # No error
        >>> _check_scenario_batch(9, CopulaPlotOptions.CDF)
        Traceback (most recent call last):
            ...
        ValueError: A figure shows from 1 to 8 scenarios, got a batch of 9
    """
    if count is None:
        return
    most = _PlotScenarios.MAX_SCENARIOS.value
    if not 1 <= count <= most:
        raise ValueError(
            f"A figure shows from 1 to {most} scenarios, got a batch of {count}"
        )
    if plot_type is CopulaPlotOptions.SAMPLES:
        raise ValueError(
            "CopulaPlotOptions.SAMPLES shows one scenario, got a batch of "
            f"{count} scenarios: plot the samples of one scenario of the batch"
        )


def _member(tree: Any, position: int) -> Any:
    """Return one member of a batch: every leaf at one index, taken on the host.

    Each leaf is indexed with NumPy and put back on the device, so a batch of
    any size, and any position in it, compiles nothing. Indexing a JAX array
    directly would compile an indexing operation for each new batch size.

    Args:
        tree: A concrete pytree whose leaves share a leading batch axis.
        position: The member's index along that axis.

    Returns:
        Any: The pytree without the batch axis, with JAX arrays as leaves.

    Example:
        >>> _member({"a": np.asarray([[1.0, 2.0], [3.0, 4.0]])}, 1)
        {'a': Array([3., 4.], dtype=float64)}
    """
    return jax.tree.map(lambda leaf: jnp.asarray(np.asarray(leaf)[position]), tree)


def _first_member(tree: Any) -> Any:
    """Return the first member of a batch: every leaf at index 0.

    Args:
        tree: A concrete pytree whose leaves share a leading batch axis.

    Returns:
        Any: The pytree without the batch axis, taken as ``_member`` takes it.

    Example:
        >>> _first_member({"a": np.asarray([[1.0, 2.0], [3.0, 4.0]])})
        {'a': Array([1., 2.], dtype=float64)}
    """
    return _member(tree, 0)


def _check_fitted(model: MetalogCopula) -> None:
    """Check each marginal's fit, by the marginal's own check.

    Args:
        model: One concrete model.

    Raises:
        NotFittedError: If a marginal has no coefficients.
        checkify.JaxRuntimeError: If a marginal's fit is infeasible.
    """  # noqa: DOC502 -- assert_fitted raises these on the caller's behalf
    for marginal in model.marginals:
        marginal.assert_fitted()


def _as_tuple(name: str, values: object) -> tuple:
    """Return a sequence argument as a tuple.

    Args:
        name: The argument's name, for the error.
        values: The argument's value.

    Returns:
        tuple: The items, in order.

    Raises:
        ValueError: If ``values`` is a string or can't be iterated.

    Example:
        >>> _as_tuple("variables", [2, 0])
        (2, 0)
    """
    if isinstance(values, str):
        raise ValueError(f"{name} must be a sequence, got the string {values!r}")
    try:
        return tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a sequence, got {values!r}") from error


def _is_position(value: object, dim: int) -> bool:
    """Return whether a value is a column position of a d-variable model.

    Args:
        value: The value.
        dim: The number of variables d.

    Returns:
        bool: True for an integer from 0 to d - 1 that isn't a bool.

    Example:
        >>> _is_position(2, 3), _is_position(3, 3), _is_position(1.0, 3)
        (True, False, False)
    """
    is_integer = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    return is_integer and 0 <= value < dim


def _variables(dim: int, variables: Sequence[int] | None) -> tuple[int, ...]:
    """Return the plotted column positions.

    Args:
        dim: The number of variables d.
        variables: The ``variables`` argument, or None for every column.

    Returns:
        tuple[int, ...]: The positions, in the order given; 0 to d - 1 by
        default.

    Raises:
        ValueError: If ``variables`` is empty, repeats a position, or holds
            anything but integers from 0 to d - 1.

    Example:
        >>> _variables(3, [2, 0])
        (2, 0)
        >>> _variables(3, [0, 3])
        Traceback (most recent call last):
            ...
        ValueError: variables must be distinct column positions, integers \
from 0 to 2, and at least one, got [0, 3]
    """
    if variables is None:
        return tuple(range(dim))
    chosen = _as_tuple("variables", variables)
    are_positions = bool(chosen) and all(_is_position(value, dim) for value in chosen)
    if not are_positions or len(set(chosen)) != len(chosen):
        raise ValueError(
            "variables must be distinct column positions, integers from 0 to "
            f"{dim - 1}, and at least one, got {variables!r}"
        )
    return tuple(int(value) for value in chosen)


def _check_pair_grid_size(count: int, fewest: int) -> None:
    """Check the number of variables of a pair grid.

    Args:
        count: The number of variables the grid would show.
        fewest: The fewest it may show.

    Raises:
        ValueError: If ``count`` is below ``fewest`` or above
            ``_PlotPairGrid.MAX_PAIR_VARIABLES``, stating the limit, how to
            choose variables and that ``DEPENDENCE`` shows every variable.

    Example:
        >>> _check_pair_grid_size(8, 2)  # No error
        >>> _check_pair_grid_size(9, 2)
        Traceback (most recent call last):
            ...
        ValueError: A pair grid shows from 2 to 8 variables, got 9: choose \
them with variables, or plot CopulaPlotOptions.DEPENDENCE, which shows every \
variable
    """
    most = _PlotPairGrid.MAX_PAIR_VARIABLES.value
    if not fewest <= count <= most:
        raise ValueError(_PAIR_GRID_SIZE.format(fewest=fewest, most=most, count=count))


def _check_variable_count(plot_type: CopulaPlotOptions, count: int) -> None:
    """Check the number of variables of a joint model's view.

    Args:
        plot_type: The plot type.
        count: The number of plotted variables.

    Raises:
        ValueError: If ``DEPENDENCE`` has fewer than 2 variables, or a pair
            grid fewer than 2 or more than
            ``_PlotPairGrid.MAX_PAIR_VARIABLES``.

    Example:
        >>> _check_variable_count(CopulaPlotOptions.DEPENDENCE, 12)  # No error
        >>> _check_variable_count(CopulaPlotOptions.DEPENDENCE, 1)
        Traceback (most recent call last):
            ...
        ValueError: CopulaPlotOptions.DEPENDENCE needs at least 2 variables, \
got 1 in variables
    """  # noqa: DOC502 -- _check_pair_grid_size raises the pair grid's error
    if plot_type is not CopulaPlotOptions.DEPENDENCE:
        _check_pair_grid_size(count, _MIN_PAIR_VARIABLES)
    elif count < _MIN_PAIR_VARIABLES:
        raise ValueError(
            "CopulaPlotOptions.DEPENDENCE needs at least "
            f"{_MIN_PAIR_VARIABLES} variables, got {count} in variables"
        )


def _check_free_variables(
    plot_type: CopulaPlotOptions, modes: object, variables: tuple[int, ...]
) -> None:
    """Check that a scenario's samples view has variables to draw.

    The samples view draws the plotted variables that aren't ``EQUAL``, so its
    limits count only those. Other views aren't checked.

    Args:
        plot_type: The plot type.
        modes: The (d,) concrete modes of one scenario.
        variables: The plotted column positions.

    Raises:
        ValueError: If the plot type is ``SAMPLES`` and every plotted variable
            is ``EQUAL``, or more than ``_PlotPairGrid.MAX_PAIR_VARIABLES``
            aren't.

    Example:
        >>> _check_free_variables(CopulaPlotOptions.SAMPLES, [1, 2, 0], (0, 1))
        >>> _check_free_variables(CopulaPlotOptions.SAMPLES, [1, 2, 0], (0,))
        Traceback (most recent call last):
            ...
        ValueError: CopulaPlotOptions.SAMPLES needs a plotted variable that \
isn't EQUAL: every variable in variables is fixed at its value
    """  # noqa: DOC502 -- _check_pair_grid_size raises the pair grid's error
    if plot_type is not CopulaPlotOptions.SAMPLES:
        return
    plotted_modes = np.asarray(modes)[list(variables)]
    free = int(np.count_nonzero(plotted_modes != ConditionMode.EQUAL.value))
    if free < _MIN_FREE_VARIABLES:
        raise ValueError(
            "CopulaPlotOptions.SAMPLES needs a plotted variable that isn't "
            "EQUAL: every variable in variables is fixed at its value"
        )
    _check_pair_grid_size(free, _MIN_FREE_VARIABLES)


def _strings(name: str, values: object, count: int, each: str) -> tuple[str, ...]:
    """Return a sequence argument as a tuple of strings of a given length.

    Args:
        name: The argument's name, for the error.
        values: The argument's value.
        count: The number of strings it must hold.
        each: What each string names, for the error.

    Returns:
        tuple[str, ...]: The strings, in order.

    Raises:
        ValueError: If ``values`` isn't ``count`` strings.

    Example:
        >>> _strings("labels", ["a", "b"], 2, "plotted variable")
        ('a', 'b')
        >>> _strings("labels", ["a"], 2, "plotted variable")
        Traceback (most recent call last):
            ...
        ValueError: labels must hold one string per plotted variable (2), \
got ['a']
    """
    items = _as_tuple(name, values)
    if len(items) != count or not all(isinstance(item, str) for item in items):
        raise ValueError(
            f"{name} must hold one string per {each} ({count}), got {values!r}"
        )
    return items


def _labels(
    model: MetalogCopula, variables: tuple[int, ...], labels: Sequence[str] | None
) -> tuple[str, ...]:
    """Return the plotted variables' labels.

    Args:
        model: One concrete model.
        variables: The plotted column positions.
        labels: The ``labels`` argument, or None for the defaults.

    Returns:
        tuple[str, ...]: One label per plotted variable; by default
        ``column {position} (ID {variable_id})``.

    Raises:
        ValueError: If ``labels`` isn't one string per plotted variable.
    """  # noqa: DOC502 -- _strings raises it
    if labels is not None:
        return _strings("labels", labels, len(variables), "plotted variable")
    ids = np.asarray(model.variable_ids)
    return tuple(
        f"column {position} (ID {int(ids[position])})" for position in variables
    )


def _scenario_labels(
    count: int | None, scenario_labels: Sequence[str] | None
) -> tuple[str, ...]:
    """Return the scenarios' names.

    Args:
        count: The number of scenarios of the batch, or None for one scenario.
        scenario_labels: The ``scenario_labels`` argument, or None for the
            defaults.

    Returns:
        tuple[str, ...]: One name per scenario; by default
        ``scenario {position}``, counted from 0. A single scenario has one.

    Raises:
        ValueError: If ``scenario_labels`` is given for a single scenario, or
            isn't one string per scenario of the batch.

    Example:
        >>> _scenario_labels(None, None), _scenario_labels(2, None)
        (('scenario 0',), ('scenario 0', 'scenario 1'))
        >>> _scenario_labels(2, ["low", "high"])
        ('low', 'high')
    """  # noqa: DOC502 -- _strings raises the batch's error
    if scenario_labels is None:
        return tuple(f"scenario {position}" for position in range(count or 1))
    if count is None:
        raise ValueError(
            "scenario_labels names the scenarios of a batch, and this is a "
            f"single scenario, got {scenario_labels!r}"
        )
    return _strings("scenario_labels", scenario_labels, count, "scenario")


def _resolution(resolution: object) -> int:
    """Return the resolution of a pair panel.

    Args:
        resolution: The ``resolution`` argument, or None for the default.

    Returns:
        int: The cells along each axis; ``_PlotResolution.RESOLUTION`` by
        default.

    Raises:
        ValueError: If ``resolution`` isn't an integer from
            ``_PlotResolution.MIN_RESOLUTION`` to ``MAX_RESOLUTION``.

    Example:
        >>> _resolution(None), _resolution(64)
        (32, 64)
        >>> _resolution(7)
        Traceback (most recent call last):
            ...
        ValueError: resolution must be an integer from 8 to 128, got 7
    """
    if resolution is None:
        return _PlotResolution.RESOLUTION.value
    fewest = _PlotResolution.MIN_RESOLUTION.value
    most = _PlotResolution.MAX_RESOLUTION.value
    is_integer = isinstance(resolution, (int, np.integer)) and not isinstance(
        resolution, bool
    )
    if not is_integer or not fewest <= resolution <= most:
        raise ValueError(
            f"resolution must be an integer from {fewest} to {most}, got {resolution!r}"
        )
    return int(resolution)


def _check_sampler_accepts(
    sampler: Callable[[MetalogRandomVariableParameters], Any],
    rv_params: MetalogRandomVariableParameters,
) -> None:
    """Check sampling settings by the sampling operation's own rules.

    The operation is called with the settings, so its rules aren't copied
    here. Its samples aren't kept.

    Args:
        sampler: The model's or the scenario's sampling method.
        rv_params: The sampling settings the caller gave.

    Raises:
        ValueError: If the operation rejects the settings: its own
            ``ValueError``, or one carrying the message of its
            ``AssertionError`` or ``TypeError`` and chained from it.
    """
    try:
        sampler(rv_params)
    except (AssertionError, TypeError) as error:
        raise ValueError(
            f"rv_params was rejected by the sampling operation: {error}"
        ) from error


def _sampling_settings(
    sampler: Callable[[MetalogRandomVariableParameters], Any],
    plot_type: CopulaPlotOptions,
    rv_params: object,
) -> MetalogRandomVariableParameters:
    """Return the sampling settings of the samples view.

    Settings given with the samples view are checked by the sampling operation
    itself. Given with another view they are rejected later, as an argument
    that doesn't apply, so the operation isn't run for them.

    Args:
        sampler: The model's or the scenario's sampling method.
        plot_type: The plot type.
        rv_params: The ``rv_params`` argument, or None for the defaults.

    Returns:
        MetalogRandomVariableParameters: The settings; by default the seed
        ``_PlotSampling.SEED`` of the JAX random source and
        ``_PlotSampling.SAMPLE_SIZE`` samples.

    Raises:
        ValueError: If ``rv_params`` isn't a
            ``MetalogRandomVariableParameters``, or the sampling operation
            rejects it.
    """  # noqa: DOC502 -- _check_sampler_accepts raises the operation's error
    if rv_params is None:
        return MetalogRandomVariableParameters(
            prng_params=JaxUniformDistributionParameters(seed=_PlotSampling.SEED.value),
            size=_PlotSampling.SAMPLE_SIZE.value,
        )
    if not isinstance(rv_params, MetalogRandomVariableParameters):
        raise ValueError(
            "rv_params must be a MetalogRandomVariableParameters, got "
            f"{type(rv_params).__name__}"
        )
    if plot_type is CopulaPlotOptions.SAMPLES:
        _check_sampler_accepts(sampler, rv_params)
    return rv_params


def _data(dim: int, data: ArrayLike | None) -> np.ndarray | None:
    """Return the data to overlay as a finite float64 array.

    Args:
        dim: The number of variables d.
        data: The ``data`` argument, or None.

    Returns:
        np.ndarray | None: A float64 copy of the (n, d) data, or None when
        none was given.

    Raises:
        ValueError: If ``data`` isn't numeric, isn't (n, d) with at least one
            row, or holds a NaN or an infinity.

    Example:
        >>> _data(2, [[1, 2], [3, 4]])
        array([[1., 2.],
               [3., 4.]])
        >>> _data(2, [1.0, 2.0])
        Traceback (most recent call last):
            ...
        ValueError: data must have shape (n, 2) with at least one row, got \
shape (2,)
    """  # noqa: DOC502 -- assert_condition raises the error of non-finite data
    if data is None:
        return None
    try:
        values = np.array(data, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"data must be an array of numbers: {error}") from error
    if values.ndim != _DATA_NDIM or values.shape[1] != dim or values.shape[0] < 1:
        raise ValueError(
            f"data must have shape (n, {dim}) with at least one row, got "
            f"shape {values.shape}"
        )
    assert_condition(
        np.isfinite(values).all(),
        "data must be finite: it holds a NaN or an infinity",
        error=ValueError,
    )
    return values


def _check_applies(
    name: str,
    value: object,
    plot_type: CopulaPlotOptions,
    views: tuple[CopulaPlotOptions, ...],
) -> None:
    """Reject an argument given with a view that doesn't take it.

    Args:
        name: The argument's name, for the error.
        value: The argument's value, None when it wasn't given.
        plot_type: The plot type.
        views: The plot types the argument applies to.

    Raises:
        ValueError: If the argument was given and the plot type isn't one of
            ``views``.

    Example:
        >>> _check_applies("resolution", None, CopulaPlotOptions.SAMPLES, _GRID_VIEWS)
        >>> _check_applies("resolution", 32, CopulaPlotOptions.SAMPLES, _GRID_VIEWS)
        Traceback (most recent call last):
            ...
        ValueError: resolution applies only to PDF, CDF, SF, and the plot \
type is SAMPLES: leave it out
    """
    if value is not None and plot_type not in views:
        names = ", ".join(view.name for view in views)
        raise ValueError(
            f"{name} applies only to {names}, and the plot type is "
            f"{plot_type.name}: leave it out"
        )


def _check_not_taken(name: str, value: object) -> None:
    """Reject an argument that a scenario's plot doesn't take.

    Args:
        name: The argument's name, for the error.
        value: The argument's value, None when it wasn't given.

    Raises:
        ValueError: If the argument was given.

    Example:
        >>> _check_not_taken("resolution", None)  # No error
        >>> _check_not_taken("resolution", 32)
        Traceback (most recent call last):
            ...
        ValueError: A scenario's plot takes no resolution: leave it out
    """
    if value is not None:
        raise ValueError(f"A scenario's plot takes no {name}: leave it out")


def _check_scenario_view(plot_type: CopulaPlotOptions, scale: CopulaPlotScale) -> None:
    """Reject the scale and the view a scenario doesn't have.

    Args:
        plot_type: The plot type.
        scale: The scale.

    Raises:
        ValueError: If ``scale`` is ``COPULA`` or the plot type is
            ``DEPENDENCE``.

    Example:
        >>> _check_scenario_view(CopulaPlotOptions.CDF, CopulaPlotScale.DATA)
        >>> _check_scenario_view(CopulaPlotOptions.CDF, CopulaPlotScale.COPULA)
        Traceback (most recent call last):
            ...
        ValueError: A scenario is drawn on the variables' own scales only: \
scale must be CopulaPlotScale.DATA, got CopulaPlotScale.COPULA
    """
    if scale is not CopulaPlotScale.DATA:
        raise ValueError(
            "A scenario is drawn on the variables' own scales only: scale "
            f"must be CopulaPlotScale.DATA, got CopulaPlotScale.{scale.name}"
        )
    if plot_type is CopulaPlotOptions.DEPENDENCE:
        raise ValueError(
            "A scenario has no CopulaPlotOptions.DEPENDENCE view: plot the "
            "dependence of its parent model"
        )


class _Curves(NamedTuple):
    """One curve per plotted variable, for the variables' own panels.

    Attributes:
        p: The (P,) probabilities along every curve.
        x: The (k, P) values on the scale drawn: row i is plotted variable
            i's.
        density: The (k, P) densities at ``x``.
    """

    p: np.ndarray
    x: np.ndarray
    density: np.ndarray


def _curve_probabilities() -> np.ndarray:
    """Return the probabilities along a curve.

    Returns:
        np.ndarray: ``_PlotCurve.CURVE_POINTS`` probabilities equally spaced
        across ``_PlotCurve.WINDOW``, both ends included.

    Example:
        >>> p = _curve_probabilities()
        >>> p.shape, float(p[0]), float(p[-1])
        ((201,), 0.001, 0.999)
    """
    low, high = _PlotCurve.WINDOW.value
    return np.linspace(low, high, _PlotCurve.CURVE_POINTS.value)


def _grid_lines(resolution: int) -> np.ndarray:
    """Return the grid lines of a resolution, on the copula scale.

    Args:
        resolution: The number of cells G along an axis.

    Returns:
        np.ndarray: The G + 1 probabilities equally spaced across
        ``_PlotCurve.WINDOW``, both ends included.

    Example:
        >>> print(_grid_lines(4))
        [0.001  0.2505 0.5    0.7495 0.999 ]
    """
    low, high = _PlotCurve.WINDOW.value
    return low + np.arange(resolution + 1) * (high - low) / resolution


def _columns(values: ArrayLike, variables: tuple[int, ...]) -> np.ndarray:
    """Return the plotted variables' columns of an array, on the host.

    The columns are taken with NumPy, so a new selection compiles nothing.

    Args:
        values: A concrete (rows, d) array with one column per variable.
        variables: The plotted column positions.

    Returns:
        np.ndarray: The (rows, k) columns, in the order of ``variables``.

    Example:
        >>> _columns([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], (2, 0))
        array([[3., 1.],
               [6., 4.]])
    """
    return np.asarray(values)[:, list(variables)]


def _marginal_curves(model: MetalogCopula, variables: tuple[int, ...]) -> _Curves:
    """Return each plotted variable's marginal quantile and density curve.

    Each marginal's own ``ppf`` and ``pdf`` are called at the curve's
    probabilities, as the single metalog's plot builds its density curve.

    Args:
        model: One concrete, fitted model.
        variables: The plotted column positions.

    Returns:
        _Curves: The quantiles as ``x`` and the densities at them.
    """
    p = _curve_probabilities()
    marginals = [model.marginals[position] for position in variables]
    return _Curves(
        p=p,
        x=np.stack([np.asarray(marginal.ppf(p)) for marginal in marginals]),
        density=np.stack([np.asarray(marginal.pdf(p)) for marginal in marginals]),
    )


def _uniform_margin_curves(model: MetalogCopula, request: PlotRequest) -> _Curves:
    """Return the density curves of a copula whose margins are uniform.

    Args:
        model: One concrete model. Not read: every margin is uniform.
        request: The validated request.

    Returns:
        _Curves: A density of exactly 1 at the curve's probabilities.
    """
    p = _curve_probabilities()
    x = np.tile(p, (len(request.variables), 1))
    return _Curves(p=p, x=x, density=np.ones_like(x))


def _empirical_beta_margin_curves(
    model: EmpiricalBetaMetalogCopula, request: PlotRequest
) -> _Curves:
    """Return the empirical beta copula's margins as step curves of density.

    A variable's margin follows its ranks, and isn't uniform when the data had
    ties. Its density is drawn as the margin's rise over each step between two
    grid lines of the request's resolution, divided by the step: the average
    density over the step. Each step is a flat segment between its two grid
    lines, so a curve has 2 G points for G steps.

    Args:
        model: One concrete empirical beta model.
        request: The validated request.

    Returns:
        _Curves: The grid lines, each inner one twice, and the steps' average
        densities.
    """
    lines = _grid_lines(request.resolution)
    ranks = _columns(model.ranks, request.variables)
    margin = np.asarray(empirical_beta_margin(ranks, model.num_rows, lines))
    step_density = np.diff(margin, axis=1) / np.diff(lines)
    edges = np.repeat(lines, 2)[1:-1]
    return _Curves(
        p=edges,
        x=np.tile(edges, (len(request.variables), 1)),
        density=np.repeat(step_density, 2, axis=1),
    )


# The copula's one-variable margin on the copula scale, by family: the curves
# of the diagonal panels of a figure drawn on that scale.
_COPULA_MARGIN_CURVES: dict[CopulaFamily, Callable[[Any, PlotRequest], _Curves]] = {
    CopulaFamily.EMPIRICAL_BETA: _empirical_beta_margin_curves,
    CopulaFamily.STUDENT_T: _uniform_margin_curves,
}


def _diagonal_curves(model: MetalogCopula, request: PlotRequest) -> _Curves:
    """Return the curves of the diagonal panels, on the request's scale.

    Args:
        model: One concrete, fitted model.
        request: The validated request.

    Returns:
        _Curves: Each marginal's density curve on the variables' own scales,
        and the copula's one-variable margin's on the copula scale.
    """
    if request.scale is CopulaPlotScale.DATA:
        return _marginal_curves(model, request.variables)
    return _COPULA_MARGIN_CURVES[model.family](model, request)


def _copula_scale_data(data: np.ndarray) -> np.ndarray:
    """Return the data on the copula scale: average ranks over n + 1.

    Each column is ranked by the copula's own rank code, ties sharing the mean
    of the ranks they span. The rows are padded with zeros on the host to the
    padded row count of their power-of-two band, and the row count is passed
    as a value, so a new row count in the same band compiles nothing. The
    padded rows are dropped on the host.

    Args:
        data: The (n, d) finite data, on the variables' own scales.

    Returns:
        np.ndarray: The (n, d) average ranks within each column divided by
        n + 1, strictly between 0 and 1.

    Example:
        >>> _copula_scale_data(np.array([[3.0, 1.0], [1.0, 1.0], [2.0, 5.0]]))
        array([[0.75 , 0.375],
               [0.25 , 0.375],
               [0.5  , 0.75 ]])
        >>> _copula_scale_data(np.array([[7.0]]))
        array([[0.5]])
    """
    num_rows = data.shape[0]
    padded = np.pad(data, ((0, padded_row_count(num_rows) - num_rows), (0, 0)))
    ranks = np.asarray(average_ranks(padded, num_rows))[:num_rows]
    return ranks / (num_rows + 1)


def _overlay(request: PlotRequest) -> np.ndarray | None:
    """Return the request's data to overlay, on the scale drawn.

    Args:
        request: The validated request.

    Returns:
        np.ndarray | None: The plotted variables' (n, k) columns of the data,
        in the order of the selection: as given on the variables' own scales,
        and on the copula scale of ``_copula_scale_data`` of all d columns.
        None when the request has no data.
    """
    if request.data is None:
        return None
    data = request.data
    if request.scale is CopulaPlotScale.COPULA:
        data = _copula_scale_data(data)
    return _columns(data, request.variables)


def _samples_view(model: MetalogCopula, request: PlotRequest) -> go.Figure:
    """Build the samples view of a joint model: a pair grid of its samples.

    The model's own sampling operation is called once for all d variables,
    ``copula_rvs`` on the copula scale and ``rvs`` otherwise, and the plotted
    columns are taken from its result, so the points are the model's samples
    whatever the selection. Every sample is drawn, in a scatter of each pair
    and in each variable's histogram, under the curve of ``_diagonal_curves``.
    With data, every data row is drawn too, as ``_overlay`` gives it, after
    the samples in each pair, and the diagonal's histograms are the data's.

    Args:
        model: One concrete, fitted model.
        request: The validated request.

    Returns:
        go.Figure: The finished figure, not displayed.

    Example:
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.copula.fit import fit_copula
        >>> rng = np.random.default_rng(0)
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.Feasible,
        ...     lower_bound=0.0, upper_bound=0.0, num_terms=5
        ... )
        >>> model = fit_copula(rng.standard_normal((200, 2)), params, (101, 205))
        >>> request = PlotRequest(
        ...     option=CopulaPlotOptions.SAMPLES,
        ...     scale=CopulaPlotScale.COPULA,
        ...     variables=(0, 1),
        ...     labels=("cost", "weeks"),
        ...     resolution=_PlotResolution.RESOLUTION.value,
        ...     rv_params=MetalogRandomVariableParameters(
        ...         prng_params=JaxUniformDistributionParameters(seed=0), size=50
        ...     ),
        ...     data=None,
        ...     scenario_labels=(),
        ... )
        >>> figure = _samples_view(model, request)
        >>> [type(trace).__name__ for trace in figure.data]
        ['Histogram', 'Scatter', 'Scatter', 'Histogram', 'Scatter']
        >>> figure.data[2].x.shape
        (50,)
    """
    on_copula_scale = request.scale is CopulaPlotScale.COPULA
    sampler = model.copula_rvs if on_copula_scale else model.rvs
    curves = _diagonal_curves(model, request)
    return _figures.samples_pair_grid(
        samples=_columns(sampler(request.rv_params), request.variables),
        curve_x=curves.x,
        curve_density=curves.density,
        labels=request.labels,
        family=model.family,
        scale=request.scale,
        data=_overlay(request),
    )


class _PairGrid(NamedTuple):
    """Every pair's probabilities on the grid, on the host.

    For k plotted variables and G + 1 grid lines, on the copula scale. Entry
    [i, j] of the first three belongs to plotted variables i and j, with
    variable i along the first grid axis; it is the transpose of entry [j, i].
    Entry [i, i] is variable i paired with itself, which no panel shows.

    Attributes:
        cumulative: (k, k, G + 1, G + 1). The probability that both variables
            are at or below their grid lines.
        survival: (k, k, G + 1, G + 1). The probability that both variables
            exceed their grid lines.
        cell_probability: (k, k, G, G). Each cell's probability: the second
            difference of ``cumulative``, floored at 0.
        margin: (k, G + 1). Each variable's cumulative margin at the grid
            lines.
    """

    cumulative: np.ndarray
    survival: np.ndarray
    cell_probability: np.ndarray
    margin: np.ndarray


class _Diagonal(NamedTuple):
    """The curve of each diagonal panel of a grid view.

    Attributes:
        x: The (k, P) values on the scale drawn: row i is plotted variable
            i's.
        y: The (k, P) heights at ``x``: a density, a cumulative probability
            or a survival probability.
    """

    x: np.ndarray
    y: np.ndarray


class _GridViewParts(NamedTuple):
    """What one of the grid views shows in its two kinds of panel.

    Attributes:
        values: Gives the (k, k, ., .) numbers of the pair panels from the
            pair grid and the (k, G + 1) grid lines on the scale drawn.
        diagonal: Gives the diagonal panels' curves from the model, the
            request and the pair grid.
    """

    values: Callable[[_PairGrid, np.ndarray], np.ndarray]
    diagonal: Callable[[MetalogCopula, PlotRequest, _PairGrid], _Diagonal]


def _scaled_lines(model: MetalogCopula, request: PlotRequest) -> np.ndarray:
    """Return each plotted variable's grid lines on the request's scale.

    Args:
        model: One concrete, fitted model.
        request: The validated request.

    Returns:
        np.ndarray: The (k, G + 1) lines: the probabilities of
        ``_grid_lines`` on the copula scale, and each marginal's quantiles of
        them on the variables' own scales.
    """
    probabilities = _grid_lines(request.resolution)
    if request.scale is CopulaPlotScale.COPULA:
        return np.tile(probabilities, (len(request.variables), 1))
    marginals = [model.marginals[position] for position in request.variables]
    return np.stack([np.asarray(marginal.ppf(probabilities)) for marginal in marginals])


def _empirical_beta_pair_grid(
    model: EmpiricalBetaMetalogCopula, request: PlotRequest
) -> _PairGrid:
    """Return every pair's grid of an empirical beta model, from its ranks.

    The plotted rank columns are taken on the host and every pair is summed in
    one pass over the rows.

    Args:
        model: One concrete empirical beta model.
        request: The validated request.

    Returns:
        _PairGrid: The kernel's arrays, as NumPy.
    """
    grid = empirical_beta_pair_grid(
        _columns(model.ranks, request.variables),
        model.num_rows,
        _grid_lines(request.resolution),
    )
    return _PairGrid(*(np.asarray(values) for values in grid))


def _comonotone_surfaces(
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the grid of a variable with a uniform margin paired with itself.

    Both coordinates are the same uniform variable, so the probability that
    both are at or below their lines is the smaller line, the probability
    that both exceed them is one minus the larger, and a cell holds
    probability only on the diagonal: the step between its two lines.

    Args:
        probabilities: The (G + 1,) grid lines.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The (G + 1, G + 1)
        cumulative probabilities, the (G + 1, G + 1) survival probabilities
        and the (G, G) cell probabilities.

    Example:
        >>> lines = np.asarray([0.25, 0.5, 0.75])
        >>> cumulative, survival, cells = _comonotone_surfaces(lines)
        >>> print(cumulative)
        [[0.25 0.25 0.25]
         [0.25 0.5  0.5 ]
         [0.25 0.5  0.75]]
        >>> print(cells)
        [[0.25 0.  ]
         [0.   0.25]]
    """
    return (
        np.minimum.outer(probabilities, probabilities),
        1 - np.maximum.outer(probabilities, probabilities),
        np.diag(np.diff(probabilities)),
    )


def _student_t_pair_grid(
    model: StudentTMetalogCopula, request: PlotRequest
) -> _PairGrid:
    """Return every pair's grid of a Student-t model, from its correlation.

    Each pair below the diagonal is one call of the bivariate t kernel with
    the pair's stored correlation and the model's degrees of freedom, both
    traced, and the mirrored pair is its transpose. Every margin is uniform,
    and a variable's entry with itself is that of ``_comonotone_surfaces``.

    Args:
        model: One concrete Student-t model.
        request: The validated request.

    Returns:
        _PairGrid: Every pair's probabilities, with the grid lines as each
        variable's margin.
    """
    probabilities = _grid_lines(request.resolution)
    correlation = np.asarray(model.correlation)
    count = len(request.variables)
    cumulative, survival, cells = (
        np.tile(values, (count, count, 1, 1))
        for values in _comonotone_surfaces(probabilities)
    )
    for row, column in zip(*np.tril_indices(count, -1), strict=True):
        rho = correlation[request.variables[row], request.variables[column]]
        pair = bivariate_t_grid(rho, model.df, probabilities)
        for filled, values in (
            (cumulative, pair.cumulative),
            (survival, pair.survival),
            (cells, pair.cell_probability),
        ):
            filled[row, column] = np.asarray(values)
            filled[column, row] = filled[row, column].T
    return _PairGrid(
        cumulative=cumulative,
        survival=survival,
        cell_probability=cells,
        margin=np.tile(probabilities, (count, 1)),
    )


# Every pair's probabilities on the grid, by family.
_PAIR_GRIDS: Final[dict[CopulaFamily, Callable[[Any, PlotRequest], _PairGrid]]] = {
    CopulaFamily.EMPIRICAL_BETA: _empirical_beta_pair_grid,
    CopulaFamily.STUDENT_T: _student_t_pair_grid,
}


def _cell_densities(grid: _PairGrid, lines: np.ndarray) -> np.ndarray:
    """Return each cell's average density: its probability over its area.

    Args:
        grid: Every pair's probabilities.
        lines: The (k, G + 1) grid lines on the scale drawn.

    Returns:
        np.ndarray: The (k, k, G, G) densities. Entry [i, j, a, b] divides the
        cell's probability by variable i's step a times variable j's step b.

    Example:
        >>> cells = np.asarray([[[[0.25, 0.0], [0.0, 0.25]]]])
        >>> grid = _PairGrid(None, None, cell_probability=cells, margin=None)
        >>> print(_cell_densities(grid, np.asarray([[0.0, 1.0, 3.0]]))[0, 0])
        [[0.25   0.    ]
         [0.     0.0625]]
    """
    steps = np.diff(lines, axis=1)
    areas = steps[:, None, :, None] * steps[None, :, None, :]
    return grid.cell_probability / areas


def _cumulative_values(grid: _PairGrid, lines: np.ndarray) -> np.ndarray:
    """Return every pair's cumulative probability at the grid points.

    Args:
        grid: Every pair's probabilities.
        lines: The grid lines on the scale drawn. Not read: a probability is
            the same on either scale.

    Returns:
        np.ndarray: The (k, k, G + 1, G + 1) cumulative probabilities.
    """
    return grid.cumulative


def _survival_values(grid: _PairGrid, lines: np.ndarray) -> np.ndarray:
    """Return every pair's survival probability at the grid points.

    Args:
        grid: Every pair's probabilities.
        lines: The grid lines on the scale drawn. Not read: a probability is
            the same on either scale.

    Returns:
        np.ndarray: The (k, k, G + 1, G + 1) probabilities that both
        variables exceed their lines.
    """
    return grid.survival


def _density_diagonal(
    model: MetalogCopula, request: PlotRequest, grid: _PairGrid
) -> _Diagonal:
    """Return each variable's density curve, as the samples view draws it.

    Args:
        model: One concrete, fitted model.
        request: The validated request.
        grid: Every pair's probabilities. Not read: ``_diagonal_curves``
            builds the curve.

    Returns:
        _Diagonal: The curves of ``_diagonal_curves`` and their densities.
    """
    curves = _diagonal_curves(model, request)
    return _Diagonal(x=curves.x, y=curves.density)


def _cumulative_diagonal(
    model: MetalogCopula, request: PlotRequest, grid: _PairGrid
) -> _Diagonal:
    """Return each variable's cumulative curve on the request's scale.

    Args:
        model: One concrete, fitted model.
        request: The validated request.
        grid: Every pair's probabilities, for the copula's margin.

    Returns:
        _Diagonal: On the variables' own scales, each marginal's quantiles
        and their probabilities. On the copula scale, the grid lines and the
        copula's one-variable margin at them.
    """
    num_variables = len(request.variables)
    if request.scale is CopulaPlotScale.DATA:
        curves = _marginal_curves(model, request.variables)
        return _Diagonal(x=curves.x, y=np.tile(curves.p, (num_variables, 1)))
    lines = _grid_lines(request.resolution)
    return _Diagonal(x=np.tile(lines, (num_variables, 1)), y=grid.margin)


def _survival_diagonal(
    model: MetalogCopula, request: PlotRequest, grid: _PairGrid
) -> _Diagonal:
    """Return each variable's survival curve: one minus its cumulative curve.

    Args:
        model: One concrete, fitted model.
        request: The validated request.
        grid: Every pair's probabilities, for the copula's margin.

    Returns:
        _Diagonal: The cumulative curve's values, and one minus its heights.
    """
    cumulative = _cumulative_diagonal(model, request, grid)
    return _Diagonal(x=cumulative.x, y=1 - cumulative.y)


# What the pair panels and the diagonal panels of each grid view show.
_GRID_VIEW_PARTS: Final[dict[CopulaPlotOptions, _GridViewParts]] = {
    CopulaPlotOptions.PDF: _GridViewParts(_cell_densities, _density_diagonal),
    CopulaPlotOptions.CDF: _GridViewParts(_cumulative_values, _cumulative_diagonal),
    CopulaPlotOptions.SF: _GridViewParts(_survival_values, _survival_diagonal),
}


def _grid_view(model: MetalogCopula, request: PlotRequest) -> go.Figure:
    """Build the density, cumulative or survival view of a joint model.

    Every pair's probabilities are computed once on the copula scale, at the
    request's resolution, and drawn at the grid lines of the request's scale.
    The three views read the same grid, so a density cell is the floored
    second difference of the cumulative view's values, divided by the cell's
    area.

    Args:
        model: One concrete, fitted model.
        request: The validated request, for ``PDF``, ``CDF`` or ``SF``.

    Returns:
        go.Figure: The finished figure, not displayed.

    Example:
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.copula.fit import fit_copula
        >>> rng = np.random.default_rng(0)
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.Feasible,
        ...     lower_bound=0.0, upper_bound=0.0, num_terms=5
        ... )
        >>> model = fit_copula(rng.standard_normal((200, 2)), params, (101, 205))
        >>> request = PlotRequest(
        ...     option=CopulaPlotOptions.PDF,
        ...     scale=CopulaPlotScale.COPULA,
        ...     variables=(0, 1),
        ...     labels=("cost", "weeks"),
        ...     resolution=8,
        ...     rv_params=MetalogRandomVariableParameters(
        ...         prng_params=JaxUniformDistributionParameters(seed=0), size=50
        ...     ),
        ...     data=None,
        ...     scenario_labels=(),
        ... )
        >>> figure = _grid_view(model, request)
        >>> [type(trace).__name__ for trace in figure.data]
        ['Scatter', 'Heatmap', 'Scatter']
        >>> figure.data[1].z.shape, figure.data[1].x.shape
        ((8, 8), (9,))
    """
    parts = _GRID_VIEW_PARTS[request.option]
    lines = _scaled_lines(model, request)
    grid = _PAIR_GRIDS[model.family](model, request)
    diagonal = parts.diagonal(model, request, grid)
    return _figures.exact_pair_grid(
        view=request.option,
        lines=lines,
        values=parts.values(grid, lines),
        curve_x=diagonal.x,
        curve_y=diagonal.y,
        labels=request.labels,
        family=model.family,
        scale=request.scale,
    )


def _empirical_beta_tau(
    model: EmpiricalBetaMetalogCopula, variables: tuple[int, ...]
) -> np.ndarray:
    """Return Kendall's tau-b of the plotted columns of the stored ranks.

    Args:
        model: One concrete empirical beta model.
        variables: The plotted column positions.

    Returns:
        np.ndarray: The (k, k) tau-b of the fitted data, in the order of
        ``variables``.
    """
    return np.asarray(empirical_beta_dependence(model.ranks, model.num_rows, variables))


def _student_t_tau(
    model: StudentTMetalogCopula, variables: tuple[int, ...]
) -> np.ndarray:
    """Return the Kendall's tau that the stored correlation implies.

    Args:
        model: One concrete Student-t model.
        variables: The plotted column positions.

    Returns:
        np.ndarray: The (k, k) values (2 / pi) arcsin of each pair's
        correlation, in the order of ``variables``.
    """
    return np.asarray(student_t_dependence(model.correlation, variables))


# Kendall's tau of every pair of plotted variables, by family.
_DEPENDENCE_VALUES: Final[
    dict[CopulaFamily, Callable[[Any, tuple[int, ...]], np.ndarray]]
] = {
    CopulaFamily.EMPIRICAL_BETA: _empirical_beta_tau,
    CopulaFamily.STUDENT_T: _student_t_tau,
}


def _dependence_view(model: MetalogCopula, request: PlotRequest) -> go.Figure:
    """Build the dependence view of a joint model: one matrix of Kendall's tau.

    Kendall's tau doesn't change under an increasing change of scale, so the
    request's scale isn't read and the figure is the same for either.

    Args:
        model: One concrete, fitted model.
        request: The validated request.

    Returns:
        go.Figure: The finished figure, not displayed.
    """
    return _figures.dependence_matrix(
        tau=_DEPENDENCE_VALUES[model.family](model, request.variables),
        labels=request.labels,
        family=model.family,
    )


class _Conditions(NamedTuple):
    """A scenario's stored conditions on the plotted variables, on the host.

    Attributes:
        modes: The (k,) ``ConditionMode`` values.
        lower: The (k,) ``EQUAL`` values and ``INTERVAL`` lower ends.
        upper: The (k,) ``INTERVAL`` upper ends.
    """

    modes: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


class _ScenarioViewParts(NamedTuple):
    """What one of a scenario's curve views draws for a variable.

    Attributes:
        marginal: Gives the heights of the marginal's curves from them.
        conditional: Gives one scenario's curves of the plotted variables.
    """

    marginal: Callable[[_Curves], np.ndarray]
    conditional: Callable[[ConditionalMetalogCopula, tuple[int, ...]], _Diagonal]


def _scenario_members(
    scenario: ConditionalMetalogCopula,
) -> tuple[ConditionalMetalogCopula, ...]:
    """Return the scenarios of a batch, each taken on the host, or the one given.

    Args:
        scenario: One concrete scenario, or a batch of scenarios of one model.

    Returns:
        tuple[ConditionalMetalogCopula, ...]: The scenario itself, or each
        scenario of the batch in order, as ``_member`` takes it.
    """
    shape = np.shape(scenario.modes)
    if len(shape) == _SCENARIO_NDIM:
        return (scenario,)
    return tuple(_member(scenario, position) for position in range(shape[0]))


def _conditional_quantiles(scenario: ConditionalMetalogCopula) -> jax.Array:
    """Return every variable's conditional quantiles along a curve, in one call.

    Args:
        scenario: One concrete scenario.

    Returns:
        jax.Array: The (P, d) values of ``scenario.ppf`` at the curve's
        probabilities, the same in every column.
    """
    p = _curve_probabilities()
    return scenario.ppf(np.tile(p[:, None], (1, scenario.parent.dim)))


def _conditional_densities(
    scenario: ConditionalMetalogCopula,
    quantiles: jax.Array,
    variables: tuple[int, ...],
) -> np.ndarray:
    """Return each plotted variable's own conditional density at its quantiles.

    The scenario's kernel gives each variable's log density on the copula
    scale, and the marginal's log density at the same logit turns it into the
    density on the variable's own scale.

    Args:
        scenario: One concrete scenario.
        quantiles: The (P, d) values of ``_conditional_quantiles``.
        variables: The plotted column positions.

    Returns:
        np.ndarray: The (k, P) densities, in the order of ``variables``.
    """
    marginals = scenario.parent.marginals
    logits = scenario.parent._marginal_logits(quantiles)
    log_copula = np.asarray(scenario._conditional_marginal_logpdf_logits(logits))
    logits = np.asarray(logits)
    log_densities = [
        log_copula[:, position]
        + np.asarray(marginals[position]._logpdf_logit(logits[:, position]))
        for position in variables
    ]
    return np.exp(np.stack(log_densities))


def _conditional_density_curves(
    scenario: ConditionalMetalogCopula, variables: tuple[int, ...]
) -> _Diagonal:
    """Return each plotted variable's conditional density curve.

    Args:
        scenario: One concrete scenario.
        variables: The plotted column positions.

    Returns:
        _Diagonal: The conditional quantiles and the densities at them.
    """
    quantiles = _conditional_quantiles(scenario)
    return _Diagonal(
        x=_columns(quantiles, variables).T,
        y=_conditional_densities(scenario, quantiles, variables),
    )


def _conditional_cumulative_curves(
    scenario: ConditionalMetalogCopula, variables: tuple[int, ...]
) -> _Diagonal:
    """Return each plotted variable's conditional cumulative curve.

    The conditional quantile at p has cumulative probability p, so the
    heights are the probabilities themselves and need no second solve.

    Args:
        scenario: One concrete scenario.
        variables: The plotted column positions.

    Returns:
        _Diagonal: The conditional quantiles and their probabilities.
    """
    x = _columns(_conditional_quantiles(scenario), variables).T
    return _Diagonal(x=x, y=np.tile(_curve_probabilities(), (len(variables), 1)))


def _conditional_survival_curves(
    scenario: ConditionalMetalogCopula, variables: tuple[int, ...]
) -> _Diagonal:
    """Return each plotted variable's conditional survival curve.

    Args:
        scenario: One concrete scenario.
        variables: The plotted column positions.

    Returns:
        _Diagonal: The conditional quantiles, and one minus their
        probabilities.
    """
    cumulative = _conditional_cumulative_curves(scenario, variables)
    return _Diagonal(x=cumulative.x, y=1.0 - cumulative.y)


def _density_heights(curves: _Curves) -> np.ndarray:
    """Return the densities of curves.

    Args:
        curves: One curve per plotted variable.

    Returns:
        np.ndarray: The (k, P) densities.
    """
    return curves.density


def _cumulative_heights(curves: _Curves) -> np.ndarray:
    """Return the cumulative probabilities along curves at quantiles.

    Args:
        curves: One curve per plotted variable, at quantiles of ``curves.p``.

    Returns:
        np.ndarray: The (k, P) probabilities, ``curves.p`` on every row.
    """
    return np.tile(curves.p, (len(curves.x), 1))


def _survival_heights(curves: _Curves) -> np.ndarray:
    """Return the survival probabilities along curves at quantiles.

    Args:
        curves: One curve per plotted variable, at quantiles of ``curves.p``.

    Returns:
        np.ndarray: The (k, P) probabilities, one minus ``curves.p``.
    """
    return 1.0 - _cumulative_heights(curves)


# What the marginal's and a scenario's curves show, by scenario curve view.
_SCENARIO_VIEW_PARTS: Final[dict[CopulaPlotOptions, _ScenarioViewParts]] = {
    CopulaPlotOptions.PDF: _ScenarioViewParts(
        _density_heights, _conditional_density_curves
    ),
    CopulaPlotOptions.CDF: _ScenarioViewParts(
        _cumulative_heights, _conditional_cumulative_curves
    ),
    CopulaPlotOptions.SF: _ScenarioViewParts(
        _survival_heights, _conditional_survival_curves
    ),
}


def _stored_conditions(
    scenario: ConditionalMetalogCopula, variables: tuple[int, ...]
) -> _Conditions:
    """Return a scenario's stored conditions on the plotted variables.

    Args:
        scenario: One concrete scenario.
        variables: The plotted column positions.

    Returns:
        _Conditions: The modes and both ends as stored, in the order of
        ``variables``.
    """
    columns = list(variables)
    return _Conditions(
        modes=np.asarray(scenario.modes)[columns],
        lower=np.asarray(scenario.lower)[columns],
        upper=np.asarray(scenario.upper)[columns],
    )


def _legend_names(
    scenario: ConditionalMetalogCopula, request: PlotRequest
) -> tuple[str, ...] | None:
    """Return the scenarios' legend names, or None for a single scenario.

    Args:
        scenario: One concrete scenario, or a batch of scenarios of one model.
        request: The validated request.

    Returns:
        tuple[str, ...] | None: The request's scenario labels for a batch;
        None for a single scenario, which the figure names itself.
    """
    if np.ndim(scenario.modes) == _SCENARIO_NDIM:
        return None
    return request.scenario_labels


def _scenario_curve_view(
    scenario: ConditionalMetalogCopula, request: PlotRequest
) -> go.Figure:
    """Build the density, cumulative or survival view of a scenario or a batch.

    Each scenario of a batch is drawn by the path of a single scenario, so it
    looks as it does alone. The marginal's curves are drawn once, and each
    scenario's marks come from its stored conditions.

    Args:
        scenario: One concrete scenario, or a batch of scenarios of one model.
        request: The validated request, for ``PDF``, ``CDF`` or ``SF``.

    Returns:
        go.Figure: The finished figure, not displayed.

    Example:
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.copula.fit import fit_copula
        >>> rng = np.random.default_rng(0)
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.Feasible,
        ...     lower_bound=0.0, upper_bound=0.0, num_terms=5
        ... )
        >>> model = fit_copula(rng.standard_normal((200, 2)), params, (101, 205))
        >>> modes = (ConditionMode.EQUAL.value, ConditionMode.FREE.value)
        >>> scenario = model.condition(modes, (0.3, 0.0), (0.0, 0.0))
        >>> request = PlotRequest(
        ...     option=CopulaPlotOptions.CDF,
        ...     scale=CopulaPlotScale.DATA,
        ...     variables=(0, 1),
        ...     labels=("cost", "weeks"),
        ...     resolution=_PlotResolution.RESOLUTION.value,
        ...     rv_params=MetalogRandomVariableParameters(
        ...         prng_params=JaxUniformDistributionParameters(seed=0), size=50
        ...     ),
        ...     data=None,
        ...     scenario_labels=("scenario 0",),
        ... )
        >>> figure = _scenario_curve_view(scenario, request)
        >>> [trace.name for trace in figure.data]
        ['marginal', 'conditional', 'marginal', 'conditional']
    """
    parts = _SCENARIO_VIEW_PARTS[request.option]
    members = _scenario_members(scenario)
    parent = members[0].parent
    marginal = _marginal_curves(parent, request.variables)
    curves = [parts.conditional(member, request.variables) for member in members]
    conditions = [_stored_conditions(member, request.variables) for member in members]
    return _figures.scenario_curves(
        view=request.option,
        marginal_x=marginal.x,
        marginal_y=parts.marginal(marginal),
        conditional_x=np.stack([curve.x for curve in curves]),
        conditional_y=np.stack([curve.y for curve in curves]),
        modes=np.stack([condition.modes for condition in conditions]),
        lower=np.stack([condition.lower for condition in conditions]),
        upper=np.stack([condition.upper for condition in conditions]),
        labels=request.labels,
        family=parent.family,
        scenario_labels=_legend_names(scenario, request),
    )


def _fixed_variables(
    scenario: ConditionalMetalogCopula, request: PlotRequest
) -> tuple[tuple[str, float], ...]:
    """Return every ``EQUAL`` variable of a scenario with its label and value.

    Args:
        scenario: One concrete scenario.
        request: The validated request.

    Returns:
        tuple[tuple[str, float], ...]: One (label, value) pair per ``EQUAL``
        variable, plotted or not, in column order. A plotted variable has its
        label in the request; any other its default label.
    """
    parent = scenario.parent
    given = dict(zip(request.variables, request.labels, strict=True))
    defaults = _labels(parent, tuple(range(parent.dim)), None)
    values = np.asarray(scenario.lower)
    equal = np.asarray(scenario.modes) == ConditionMode.EQUAL.value
    return tuple(
        (given.get(position, defaults[position]), float(values[position]))
        for position in map(int, np.flatnonzero(equal))
    )


def _scenario_samples_view(
    scenario: ConditionalMetalogCopula, request: PlotRequest
) -> go.Figure:
    """Build the samples view of a scenario: a pair grid of its free variables.

    The grid shows the plotted variables that aren't ``EQUAL``, in the order
    of the selection: their columns of the scenario's own samples, and on each
    diagonal the variable's conditional density, on the points of its density
    curve. The title states every ``EQUAL`` variable at its value.

    Args:
        scenario: One concrete scenario.
        request: The validated request, for ``SAMPLES``.

    Returns:
        go.Figure: The finished figure, not displayed.
    """
    modes = np.asarray(scenario.modes)
    free = tuple(
        (position, label)
        for position, label in zip(request.variables, request.labels, strict=True)
        if modes[position] != ConditionMode.EQUAL.value
    )
    variables = tuple(position for position, _ in free)
    curves = _conditional_density_curves(scenario, variables)
    return _figures.samples_pair_grid(
        samples=_columns(scenario.rvs(request.rv_params), variables),
        curve_x=curves.x,
        curve_density=curves.y,
        labels=[label for _, label in free],
        family=scenario.parent.family,
        scale=request.scale,
        fixed=_fixed_variables(scenario, request),
    )


# The builders of the views that exist, by plot type. A builder takes the model
# (or the scenario) and its validated request, and returns the finished figure.
# A plot type that isn't a key raises NotImplementedError in ``_show_view``.
_ModelView = Callable[[MetalogCopula, PlotRequest], go.Figure]
_ScenarioView = Callable[[ConditionalMetalogCopula, PlotRequest], go.Figure]
_MODEL_VIEWS: dict[CopulaPlotOptions, _ModelView] = {
    CopulaPlotOptions.SAMPLES: _samples_view,
    CopulaPlotOptions.PDF: _grid_view,
    CopulaPlotOptions.CDF: _grid_view,
    CopulaPlotOptions.SF: _grid_view,
    CopulaPlotOptions.DEPENDENCE: _dependence_view,
}
_SCENARIO_VIEWS: dict[CopulaPlotOptions, _ScenarioView] = {
    CopulaPlotOptions.SAMPLES: _scenario_samples_view,
    CopulaPlotOptions.PDF: _scenario_curve_view,
    CopulaPlotOptions.CDF: _scenario_curve_view,
    CopulaPlotOptions.SF: _scenario_curve_view,
}


def _show_view(
    views: dict[CopulaPlotOptions, Callable[[Any, PlotRequest], go.Figure]],
    kind: str,
    subject: Any,
    request: PlotRequest,
) -> go.Figure:
    """Build the requested view, and only then show it and return it.

    Args:
        views: The builders of the subject's views, by plot type.
        kind: What the subject is called in the error of a view not built.
        subject: The model or the scenario.
        request: The validated request.

    Returns:
        go.Figure: The finished figure, after ``fig.show()``.

    Raises:
        NotImplementedError: If the plot type has no builder, naming the view.
    """
    builder = views.get(request.option)
    if builder is None:
        raise NotImplementedError(
            f"The {request.option.name} view of {kind} isn't built yet"
        )
    figure = builder(subject, request)
    figure.show()
    return figure


def plot_model(
    model: MetalogCopula,
    option: CopulaPlotOptions | MetalogPlotOptions,
    *,
    scale: CopulaPlotScale = CopulaPlotScale.DATA,
    variables: Sequence[int] | None = None,
    labels: Sequence[str] | None = None,
    rv_params: MetalogRandomVariableParameters | None = None,
    resolution: int | None = None,
    data: ArrayLike | None = None,
) -> go.Figure:
    """Validate a joint model's plot request, build the figure, show it, return it.

    Every argument is checked before anything is computed for the figure, in
    the order the module docstring gives. Nothing is displayed, and no figure
    returned, unless the whole figure was built. When a call breaks several
    rules, which one the error names isn't promised.

    ``SAMPLES`` draws the model's own samples, restricted to the plotted
    variables: ``model.rvs(rv_params)`` on the variables' own scales, and
    ``model.copula_rvs(rv_params)`` on the copula scale. Without ``rv_params``
    it draws 2,000 samples (``_PlotSampling.SAMPLE_SIZE``) from the JAX random
    source with seed 0 (``_PlotSampling.SEED``). Both are fixed, so two calls
    give the same figure; pass ``rv_params`` for another seed, sample size or
    random source. Every sample is plotted and none is thinned: the figure
    holds them all, so a large sample makes a heavy figure that is slow to
    display.

    ``data`` overlays an (n, d) table, one column per variable of the model,
    on ``SAMPLES``. Every pair panel shows the samples and then every data
    row, as a second series with its own color and marker symbol, and each
    diagonal panel shows the data's histogram, scaled as a density, in place
    of the samples', under the same curve. On the ``DATA`` scale the data is
    drawn as given, values outside a marginal's support included. On the
    ``COPULA`` scale each value is drawn as its average rank within its column
    (tied values share the mean of the ranks they span) divided by n + 1, so
    a single row sits at 0.5. The data's row count needn't match the model's,
    and one row is enough.

    A figure drawn with ``data`` contains that data: its values on the
    ``DATA`` scale and its ranks on the ``COPULA`` scale, in the figure's
    arrays and its hover text. Don't share such a figure where the data must
    stay private. A figure drawn without ``data`` holds no data value, and
    nothing of the model's stored ranks or its marginals' coefficients.

    Every data row is drawn, as every sample is, and none is thinned. When the
    pair panels hold more than 20,000 points together
    (``_PlotPairGrid.WEBGL_POINTS``), counted as the sample size plus the
    data's row count, times the k(k - 1)/2 pair panels, every scatter is drawn
    with WebGL (``go.Scattergl``) so that the figure stays responsive to pan
    and zoom. The figure still grows with every row: 8 variables with 2,000
    samples and 5,000 data rows make 196,000 points and about 6 MB of figure
    JSON, which builds in well under a second once compiled and stays usable.
    For much larger data, plot fewer variables or a subset of the rows.

    ``PDF``, ``CDF`` and ``SF`` draw each pair's own joint distribution, with
    every other variable unrestricted, on a grid. Each plotted variable runs
    from its 0.001 quantile to its 0.999 quantile (``_PlotCurve.WINDOW``), with
    ``resolution`` cells along each axis: 32 by default
    (``_PlotResolution.RESOLUTION``), and any integer from 8 to 128
    (``MIN_RESOLUTION`` and ``MAX_RESOLUTION``) when given. The grid lines are
    equally spaced in probability: on the ``COPULA`` scale they are the
    probabilities 0.001 + g * 0.998 / resolution, and on the ``DATA`` scale
    each marginal's quantiles of those. ``CDF`` shows, as contours, the
    probability that both variables are at or below the grid lines, and ``SF``
    the probability that both exceed them. ``PDF`` shows each cell's average
    density: the cell's probability divided by its area on the scale drawn. The
    panel in row r and column c has plotted variable c on its horizontal axis
    and plotted variable r on its vertical axis. A diagonal panel holds the
    variable's own density, cumulative or survival curve: its marginal's on the
    ``DATA`` scale, and the copula's one-variable margin on the ``COPULA``
    scale.

    One color bar serves every pair panel of a figure. On the ``COPULA`` scale
    equal colors are equal values in every panel. In a ``PDF`` figure on the
    ``DATA`` scale a density is per unit of one variable times per unit of the
    other, so equal colors in two panels compare numbers whose units differ by
    pair. A cell's probability is a difference of cumulative values and is set
    to 0 when that difference comes out below 0, so a density cell shown as 0
    has a probability below the view's accuracy, not no probability.

    For the empirical beta family the plotted probabilities are within an
    absolute 1e-10 of the pair's exact values. Its panels are built from the
    fitted data's ranks, so its density panels follow the sample, clusters and
    gaps included, and look grainier at small row counts. For the Student-t
    family the plotted probabilities are within an absolute 1e-9 for degrees of
    freedom from 1 to 50 and pair correlations from -0.999 to 0.999. Outside
    that range they are best-effort: every plotted value stays valid (a density
    is finite and not negative, and a probability lies in [0, 1] and doesn't
    fall, or for ``SF`` rise, along either axis), with no stated accuracy. An
    error of about 1e-8 was measured at 0.5 degrees of freedom.

    ``DEPENDENCE`` shows Kendall's tau of every pair of plotted variables, at
    least 2 and with no upper limit, with 1 on the diagonal. For the Student-t
    family a value is the Kendall's tau the model implies: (2 / pi) arcsin of
    the pair's stored correlation. For the empirical beta family it is the
    tau-b of the two columns of the fitted data's ranks: a statistic of the
    sample, which the model's own Kendall's tau approaches as the row count
    grows. Kendall's tau doesn't depend on the scale, so the figure is the same
    for either ``scale`` and its title names none.

    The first figure of a kind compiles its computations, and a later one
    reuses them. A new seed, new variable IDs, new labels, another model's
    values (its ranks, correlations or degrees of freedom), another selection
    of as many variables, or a model whose row count falls in the same
    power-of-two band as one already drawn compiles nothing anew. A new plot
    type, scale, number of plotted variables, resolution, sample size or type
    of ``prng_params`` may, and so may a model with another number of
    variables, another family, marginals with other settings (also when a new
    selection brings them in), or a row count in another band.

    Overlaid data follows the same rule as the model's own rows. On the
    ``COPULA`` scale the first figure drawn with ``data`` may compile its rank
    step, and so may data whose row count falls in a new power-of-two band.
    New data values, or a new row count in a band already drawn, compile
    nothing. On the ``DATA`` scale the data is drawn as given and compiles
    nothing.

    Args:
        model: One concrete, fitted model.
        option: The plot type, a member of ``CopulaPlotOptions`` or of
            ``MetalogPlotOptions``.
        scale: The scale the figure is drawn on.
        variables: The column positions to plot, distinct and from 0 to d - 1;
            None for every column, in column order.
        labels: One label per plotted variable; None for
            ``column {position} (ID {variable_id})``.
        rv_params: The sampling settings, for ``SAMPLES`` only; None for the
            seed ``_PlotSampling.SEED`` (0) of the JAX random source and
            ``_PlotSampling.SAMPLE_SIZE`` (2,000) samples.
        resolution: The cells along each axis of a pair panel, for ``PDF``,
            ``CDF`` and ``SF`` only: an integer from 8 to 128; None for
            ``_PlotResolution.RESOLUTION`` (32).
        data: (n, d) finite data on the variables' own scales to overlay, for
            ``SAMPLES`` only: at least one row, and any number of them; None
            for no overlay.

    Returns:
        go.Figure: The figure, after ``fig.show()``.

    Raises:
        NotFittedError: If a marginal isn't fitted.
        ValueError: If a leaf of the model, or ``data``, is a JAX tracer (the
            call is inside ``jax.jit``, ``jax.vmap`` or ``jax.grad``);
            ``option`` isn't a member of either plot-type enum, or ``scale``
            of ``CopulaPlotScale`` (a bare value equal to a member's isn't
            one); the model is a batch of fits (the error says to plot one
            model of the batch); ``variables`` is empty, repeats a position,
            or holds anything but integers from 0 to d - 1; a pair grid would
            show fewer than 2 or more than
            ``_PlotPairGrid.MAX_PAIR_VARIABLES`` variables, by default or by
            selection (the error states the limit, how to choose variables,
            and that ``DEPENDENCE`` shows every variable); ``DEPENDENCE`` has
            fewer than 2 variables; ``labels`` isn't one string per plotted
            variable; ``resolution`` isn't an integer from
            ``_PlotResolution.MIN_RESOLUTION`` to ``MAX_RESOLUTION``, or is
            given with ``SAMPLES`` or ``DEPENDENCE``; ``rv_params`` isn't a
            ``MetalogRandomVariableParameters``, is given with a plot type
            other than ``SAMPLES``, or holds settings the model's own sampling
            operation rejects (the error carries that operation's message and
            is chained from its error); ``data`` isn't (n, d) with at least
            one row, holds a NaN or an infinity, or is given with a plot type
            other than ``SAMPLES``.
        checkify.JaxRuntimeError: If a marginal's fit is infeasible.

    Example:
        >>> import numpy as np
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.copula.fit import fit_copula
        >>> rng = np.random.default_rng(0)
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.Feasible,
        ...     lower_bound=0.0, upper_bound=0.0, num_terms=5
        ... )
        >>> model = fit_copula(rng.standard_normal((200, 2)), params, (101, 205))
        >>> figure = plot_model(model, CopulaPlotOptions.SAMPLES)
        >>> type(figure).__name__, len(figure.data)
        ('Figure', 5)
        >>> figure = plot_model(
        ...     model,
        ...     CopulaPlotOptions.SAMPLES,
        ...     scale=CopulaPlotScale.COPULA,
        ...     data=[[0.3, -1.2]],
        ... )
        >>> [trace.name for trace in figure.data]
        ['data', 'density', 'model', 'data', 'data', 'density']
        >>> figure.data[3].x, figure.data[3].y
        (array([0.5]), array([0.5]))
        >>> figure = plot_model(model, CopulaPlotOptions.CDF, resolution=8)
        >>> [type(trace).__name__ for trace in figure.data]
        ['Scatter', 'Contour', 'Scatter']
        >>> figure.data[1].z.shape
        (9, 9)
        >>> figure = plot_model(model, CopulaPlotOptions.DEPENDENCE)
        >>> figure.data[0].z.shape
        (2, 2)
        >>> plot_model(model, CopulaPlotOptions.PDF, resolution=4)
        Traceback (most recent call last):
            ...
        ValueError: resolution must be an integer from 8 to 128, got 4
    """  # noqa: DOC502 -- the checks called here raise these
    _check_concrete(model, data)
    plot_type = _plot_type(option)
    _check_scale(scale)
    _check_single_fit(model)
    _check_fitted(model)
    chosen = _variables(model.dim, variables)
    _check_variable_count(plot_type, len(chosen))
    sampler = model.copula_rvs if scale is CopulaPlotScale.COPULA else model.rvs
    request = PlotRequest(
        option=plot_type,
        scale=scale,
        variables=chosen,
        labels=_labels(model, chosen, labels),
        resolution=_resolution(resolution),
        rv_params=_sampling_settings(sampler, plot_type, rv_params),
        data=_data(model.dim, data),
        scenario_labels=(),
    )
    _check_applies("resolution", resolution, plot_type, _GRID_VIEWS)
    _check_applies("rv_params", rv_params, plot_type, _SAMPLE_VIEWS)
    _check_applies("data", data, plot_type, _SAMPLE_VIEWS)
    return _show_view(_MODEL_VIEWS, _MODEL_KIND, model, request)


def plot_scenario(
    scenario: ConditionalMetalogCopula,
    option: CopulaPlotOptions | MetalogPlotOptions,
    *,
    variables: Sequence[int] | None = None,
    labels: Sequence[str] | None = None,
    scenario_labels: Sequence[str] | None = None,
    rv_params: MetalogRandomVariableParameters | None = None,
    scale: CopulaPlotScale = CopulaPlotScale.DATA,
    data: None = None,
    resolution: None = None,
) -> go.Figure:
    """Validate a scenario's plot request, build the figure, show it, return it.

    Takes one scenario, or a batch of scenarios of one model. Every argument
    is checked before anything is computed for the figure, in the order the
    module docstring gives. Nothing is displayed, and no figure returned,
    unless the whole figure was built. When a call breaks several rules, which
    one the error names isn't promised.

    ``PDF``, ``CDF`` and ``SF`` give one panel per plotted variable, in the
    order of ``variables``, 4 panels across (``_PlotScenarios.SCENARIO_COLUMNS``)
    and with no limit on the number of variables. Every panel holds the
    marginal's curve, solid gray, from its 0.001 quantile to its 0.999
    quantile (``_PlotCurve.WINDOW``), and then the scenario's content, which
    depends on the variable's mode:

    - ``FREE``: the conditional curve.
    - ``INTERVAL``: the conditional curve, and a vertical mark at each finite
      end of the interval.
    - ``EQUAL``: a vertical mark at the value and no curve, since the value is
      known; the panel's range includes the value.

    A conditional curve is drawn at the scenario's quantiles of 201
    probabilities (``_PlotCurve.CURVE_POINTS``) from 0.001 to 0.999, all
    variables in one call of ``scenario.ppf``. ``CDF`` draws those
    probabilities, ``SF`` one minus them, and ``PDF`` the variable's own
    conditional density there, given every condition. A mark is a line with
    its own hover text, in its scenario's color and dash style. The plotted
    cumulative probabilities are within an absolute 1e-10 of the scenario's
    own ``cdf`` at the plotted values, and the densities within a relative
    1e-6 of the exact conditional density. Where the copula itself is only
    best-effort, for an interval whose probability is below 1e-12, the curves
    are still drawn and stay valid (finite, rising, a density not negative
    and a probability in [0, 1]), but those accuracies aren't promised.

    A batch of scenarios of one model, from ``condition`` with (K, d) arrays,
    is drawn in one figure for ``PDF``, ``CDF`` and ``SF``, at most 8
    scenarios (``_PlotScenarios.MAX_SCENARIOS``); a larger batch, or a batch
    with ``SAMPLES``, is rejected. Each panel holds the marginal's curve once
    and each scenario's content, drawn exactly as when that scenario is
    plotted alone. Each scenario has its own color and dash style, set by its
    position in the batch, and one legend entry that shows and hides all its
    lines, named by ``scenario_labels`` or ``scenario 0`` onwards. A single
    scenario is named ``conditional``.

    ``SAMPLES`` gives a pair grid of the plotted variables that aren't
    ``EQUAL``, in the order of ``variables``: their columns of the scenario's
    own samples ``scenario.rvs(rv_params)``, 2,000 from the JAX random source
    with seed 0 by default. At most 8 such variables
    (``_PlotPairGrid.MAX_PAIR_VARIABLES``) are drawn, and one gives a single
    panel. Each diagonal panel is a histogram of the variable's samples under
    its conditional density, on the points of its ``PDF`` curve. The title
    states every ``EQUAL`` variable of the scenario, in column order, whether
    or not ``variables`` names it, as ``label = value`` with the value to 6
    significant digits, for example ``column 0 (ID 101) = 14``. A variable
    that ``variables`` names has the label given for it; any other its
    default label.

    The first figure of a kind compiles its computations, and a later one
    reuses them. A batch of another number of scenarios, new condition
    values, or another pattern of modes compiles nothing anew; for
    ``SAMPLES``, another pattern with as many plotted variables that aren't
    ``EQUAL`` doesn't either. A new plot type, number of plotted variables,
    sample size or type of ``prng_params`` may compile anew, and so may a
    scenario of another model whose own choices differ.

    ``scale``, ``data`` and ``resolution`` are accepted so that giving them
    raises the ``ValueError`` below and not Python's unknown-argument error.

    Args:
        scenario: One concrete scenario, or a batch of at most
            ``_PlotScenarios.MAX_SCENARIOS`` scenarios of one model.
        option: The plot type, a member of ``CopulaPlotOptions`` or of
            ``MetalogPlotOptions``.
        variables: The column positions to plot, one or more, distinct and
            from 0 to d - 1; None for every column, in column order.
        labels: One label per plotted variable; None for
            ``column {position} (ID {variable_id})``.
        scenario_labels: One name per scenario of a batch; None for
            ``scenario {position}``, counted from 0.
        rv_params: The sampling settings, for ``SAMPLES`` only; None for the
            seed ``_PlotSampling.SEED`` and ``_PlotSampling.SAMPLE_SIZE``
            samples.
        scale: ``CopulaPlotScale.DATA``, the only scale a scenario has.
        data: Not supported: anything but None is rejected.
        resolution: Not supported: anything but None is rejected.

    Returns:
        go.Figure: The figure, after ``fig.show()``.

    Raises:
        NotFittedError: If a marginal of the parent model isn't fitted.
        ValueError: If a leaf of the scenario, or ``data``, is a JAX tracer
            (the call is inside ``jax.jit``, ``jax.vmap`` or ``jax.grad``);
            ``option`` isn't a member of either plot-type enum, or ``scale``
            of ``CopulaPlotScale`` (a bare value equal to a member's isn't
            one); it is a scenario of a batch of fits (the error says to plot
            one model of the batch); a batch has more than
            ``_PlotScenarios.MAX_SCENARIOS`` scenarios, or is given with
            ``SAMPLES``; ``variables`` is empty, repeats a position, or holds
            anything but integers from 0 to d - 1; with ``SAMPLES``, every
            plotted variable is ``EQUAL``, or more than
            ``_PlotPairGrid.MAX_PAIR_VARIABLES`` aren't; ``labels`` isn't one
            string per plotted variable; ``scenario_labels`` isn't one string
            per scenario of a batch, or is given for a single scenario;
            ``resolution`` or ``data`` is given; ``rv_params`` isn't a
            ``MetalogRandomVariableParameters``, is given with a plot type
            other than ``SAMPLES``, or holds settings the scenario's own
            sampling operation rejects (the error carries that operation's
            message and is chained from its error); ``scale`` is ``COPULA``;
            or the plot type is ``DEPENDENCE``.
        checkify.JaxRuntimeError: If a marginal's fit is infeasible.

    Example:
        >>> import numpy as np
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.copula.enums import ConditionMode
        >>> from metalog_jax.copula.fit import fit_copula
        >>> rng = np.random.default_rng(0)
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.Feasible,
        ...     lower_bound=0.0, upper_bound=0.0, num_terms=5
        ... )
        >>> model = fit_copula(rng.standard_normal((200, 2)), params, (101, 205))
        >>> modes = (ConditionMode.EQUAL.value, ConditionMode.FREE.value)
        >>> scenario = model.condition(modes, (0.3, 0.0), (0.0, 0.0))
        >>> figure = plot_scenario(scenario, CopulaPlotOptions.CDF)
        >>> [trace.name for trace in figure.data]
        ['marginal', 'conditional', 'marginal', 'conditional']
        >>> figure = plot_scenario(scenario, CopulaPlotOptions.SAMPLES)
        >>> figure.layout.title.text.endswith("column 0 (ID 101) = 0.3")
        True
        >>> plot_scenario(scenario, CopulaPlotOptions.DEPENDENCE)
        Traceback (most recent call last):
            ...
        ValueError: A scenario has no CopulaPlotOptions.DEPENDENCE view: plot \
the dependence of its parent model
    """  # noqa: DOC502 -- the checks called here raise these
    _check_concrete(scenario, data)
    plot_type = _plot_type(option)
    _check_scale(scale)
    count = _scenario_count(scenario)
    _check_scenario_batch(count, plot_type)
    parent = scenario.parent if count is None else _first_member(scenario.parent)
    _check_fitted(parent)
    chosen = _variables(parent.dim, variables)
    _check_free_variables(plot_type, scenario.modes, chosen)
    plotted_labels = _labels(parent, chosen, labels)
    names = _scenario_labels(count, scenario_labels)
    _check_not_taken("resolution", resolution)
    settings = _sampling_settings(scenario.rvs, plot_type, rv_params)
    _check_not_taken("data", data)
    _check_applies("rv_params", rv_params, plot_type, _SAMPLE_VIEWS)
    _check_scenario_view(plot_type, scale)
    request = PlotRequest(
        option=plot_type,
        scale=scale,
        variables=chosen,
        labels=plotted_labels,
        resolution=_PlotResolution.RESOLUTION.value,
        rv_params=settings,
        data=None,
        scenario_labels=names,
    )
    return _show_view(_SCENARIO_VIEWS, _SCENARIO_KIND, scenario, request)
