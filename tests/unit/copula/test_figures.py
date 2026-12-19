# Copyright: Travis Jefferies 2026
"""Tests for the figures ``metalog_jax.copula._figures`` assembles.

``_figures`` turns NumPy arrays, labels and enum members into a
``plotly.graph_objects.Figure``. It reads no model and runs no JAX, so every
figure here is built from arrays made in the test.

The samples pair grid is built by::

    _figures.samples_pair_grid(
        samples=...,        # (n, k) float64: one row per sample
        curve_x=...,        # (k, P) float64: each variable's curve, horizontal
        curve_density=...,  # (k, P) float64: each variable's density at curve_x
        labels=...,         # k strings, one per variable
        family=...,         # a CopulaFamily member, for the title
        scale=...,          # a CopulaPlotScale member, for the title
    )

Every argument is keyword-only. Variable ``i`` is column ``i`` of ``samples``,
row ``i`` of the two curve arrays and ``labels[i]``.

The density, cumulative and survival pair grids are built by::

    _figures.exact_pair_grid(
        view=...,     # CopulaPlotOptions.PDF, .CDF or .SF
        lines=...,    # (k, G + 1) float64: each variable's grid lines
        values=...,   # (k, k, G, G) for PDF, (k, k, G + 1, G + 1) otherwise
        curve_x=...,  # (k, P) float64: each variable's curve, horizontal
        curve_y=...,  # (k, P) float64: each variable's curve, vertical
        labels=...,   # k strings, one per variable
        family=...,   # a CopulaFamily member, for the title
        scale=...,    # a CopulaPlotScale member, for the title
    )

``lines[i]`` holds variable ``i``'s G + 1 grid lines on the scale drawn, and
``values[i, j, a, b]`` is the plotted number of the pair (i, j) at variable
``i``'s position ``a`` and variable ``j``'s position ``b``: a cell between two
neighboring lines for ``PDF`` (already divided by the cell's area), a grid
line for ``CDF`` and ``SF``. ``values[j, i]`` is the transpose of
``values[i, j]``. Plotly reads ``z[vertical][horizontal]``, so panel (r, c)
draws ``values[r, c]`` as it is.

The dependence matrix is built by::

    _figures.dependence_matrix(
        tau=...,     # (k, k) float64: symmetric, with a unit diagonal
        labels=...,  # k strings, one per variable
        family=...,  # a CopulaFamily member, for the title
    )

It takes no scale, because Kendall's tau is the same on either. Its heat map
sits on the positions 0 to k - 1 along both axes, so the labels are read from
the axes' tick text and, for hover text, from the trace's ``customdata``:
``customdata[r][c]`` holds the labels of row ``r`` and of column ``c``.

A scenario's density, cumulative or survival curves, for one scenario or a
batch of S scenarios of one model, are built by::

    _figures.scenario_curves(
        view=...,             # CopulaPlotOptions.PDF, .CDF or .SF
        marginal_x=...,       # (k, P) float64: each variable's own curve
        marginal_y=...,       # (k, P) float64
        conditional_x=...,    # (S, k, P) float64: each scenario's curves
        conditional_y=...,    # (S, k, P) float64
        modes=...,            # (S, k) integers: ConditionMode values
        lower=...,            # (S, k) float64: EQUAL values, INTERVAL lower ends
        upper=...,            # (S, k) float64: INTERVAL upper ends
        labels=...,           # k strings, one per variable
        family=...,           # a CopulaFamily member, for the title
        scenario_labels=...,  # S strings, or left out for one scenario
    )

One scenario is a batch of one: its arrays have a leading axis of length 1.
Without ``scenario_labels`` there must be one scenario, and its legend entry
is "conditional". Variable ``i`` has one panel, in row ``i // C`` and column
``i % C`` of a grid ``C = _PlotScenarios.SCENARIO_COLUMNS`` across. The panel
holds the variable's marginal curve, named "marginal", and then for each
scenario ``s`` what ``modes[s, i]`` says: for ``FREE`` the conditional curve;
for ``INTERVAL`` the conditional curve and a mark at each finite one of
``lower[s, i]`` and ``upper[s, i]``; for ``EQUAL`` a mark at ``lower[s, i]``
and no curve, whatever ``conditional_x[s, i]`` holds. Every entry a mode does
not name is ignored. A mark is a line trace with one horizontal position,
which reaches at least from the lowest to the highest point of the panel's
marginal curve and of its own scenario's curve, and of no other scenario's:
a scenario's traces hold the same numbers in a batch as when it is drawn
alone. The function takes no scale: a scenario is drawn on the variables' own
scales.

A scenario's samples are drawn by ``samples_pair_grid`` on the variables that
are not fixed, with one more keyword argument::

    fixed=...,  # (label, value) pairs: every variable the scenario fixes

Each pair is written into the title as ``label = value``, in the order given,
the value to 6 significant digits with trailing zeros dropped.

The user's data is overlaid on a joint model's samples by one more keyword
argument of ``samples_pair_grid``::

    data=...,  # (m, k) float64 on the scale drawn, or None (the default)

Row ``j`` of ``data`` is one observation and column ``i`` is variable ``i``,
already on the scale the samples are drawn on (the caller ranks it for the
copula scale). Its row count m needn't equal the samples' and may be 1. Each
pair panel then holds two scatters, the samples' and then the data's, every
row of each as given; the two series differ in name ("model" and "data"),
marker symbol and color. Each diagonal panel holds the data's histogram in
place of the samples', and then the variable's curve as before. ``data=None``
gives the figure drawn without it. The data's points count toward the WebGL
limit as the samples' do: (n + m) times the number of pair panels.

Panels are found by where their axes sit, never by axis number: a trace's
panel is the pair (row, column) of its vertical axis' domain counted from the
top and its horizontal axis' domain counted from the left. Panel (i, i) is
variable ``i``'s diagonal panel, and panel (r, c) with c < r is the pair panel
of variables ``c`` (horizontal) and ``r`` (vertical).

"One axis range per variable" is read from the layout: an axis takes the range
of the axis it ``matches``, and an explicit ``range`` otherwise. Every axis
that shows a variable must resolve to the same explicit range or to the same
matched axis.

Every comparison of plotted values is exact (``assert_array_equal``): the
figure holds the arrays it was given, so no tolerance is needed. The module
under test is imported inside each test, so a missing module fails the tests
and not the collection of this file.
"""

import importlib
import re
from types import ModuleType
from typing import Any

import numpy as np
import plotly.graph_objects as go
from absl.testing import absltest, parameterized

from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
    _PlotPairGrid,
    _PlotScenarios,
)

_SEED = 20261218
# Few enough samples that every scatter is far below the WebGL limit, even in
# the 28 pair panels of 8 variables (28 * 50 = 1,400 points).
_NUM_SAMPLES = 50
# Points on each diagonal curve: enough to tell a curve from a single mark.
_CURVE_POINTS = 5
# One label per variable, up to the 8 variables one pair grid shows. No label
# is part of another, so a label found in hover text is that variable's.
_LABELS = ("cost", "weeks", "share", "yield", "price", "demand", "rate", "margin")
# Variable i's samples are centered here times i, so no two variables share
# values and a panel that plots the wrong variable is told apart.
_VARIABLE_SPACING = 10.0
# How far each curve reaches either side of its variable's center.
_CURVE_HALF_WIDTH = 3.0

# An axis with no domain spans the whole figure.
_WHOLE_DOMAIN = (0.0, 1.0)
# Two axes are in one row or column when their domains start at the same
# place, compared to this many decimals (far finer than the gap between the
# panels of an 8 by 8 grid, and coarser than rounding in the layout).
_DOMAIN_DECIMALS = 9

_SAMPLES_PHRASE = "Samples"
_FAMILY_PHRASES = {
    CopulaFamily.EMPIRICAL_BETA: "empirical beta copula",
    CopulaFamily.STUDENT_T: "Student-t copula",
}
_SCALE_PHRASES = {
    CopulaPlotScale.DATA: "variables' own scales",
    CopulaPlotScale.COPULA: "copula scale",
}

# The grid sizes checked: the smallest, the documented example and the largest.
_GRID_SIZES = (
    ("two_variables", 2),
    ("three_variables", 3),
    ("eight_variables", 8),
)

# Cells along each axis of a pair panel. It differs from the number of
# variables and of curve points in every case here, so an array read along the
# wrong axis has the wrong length.
_RESOLUTION = 6
# How much wider each variable's grid is than the one before it, so no two
# variables have the same spacing between their grid lines.
_LINE_STRETCH = 0.25
# The fixed phrase by which a title and a color bar name each exact view.
_VIEW_PHRASES = {
    CopulaPlotOptions.PDF: "Density",
    CopulaPlotOptions.CDF: "Cumulative probability",
    CopulaPlotOptions.SF: "Survival probability",
}
_EXACT_VIEWS = (
    ("density", CopulaPlotOptions.PDF),
    ("cumulative", CopulaPlotOptions.CDF),
    ("survival", CopulaPlotOptions.SF),
)
# The two views whose pair panels are contours on the grid lines.
_CONTOUR_VIEWS = _EXACT_VIEWS[1:]
# Every exact view at every grid size checked.
_EXACT_VIEWS_AND_SIZES = tuple(
    (f"{view_name}_{size_name}", view, num_variables)
    for view_name, view in _EXACT_VIEWS
    for size_name, num_variables in _GRID_SIZES
)
_FAMILIES = (
    ("empirical_beta", CopulaFamily.EMPIRICAL_BETA),
    ("student_t", CopulaFamily.STUDENT_T),
)

_DEPENDENCE_PHRASE = "Kendall's tau"
# What a dependence title adds for the empirical beta family, whose values
# are the rank correlation of the fitted data and not the copula's own tau.
_RANKS_PHRASE = "tau-b of the fitted data's ranks"
# Plotly's number format for two decimals, applied to a cell's value.
_TWO_DECIMALS = "%{z:.2f}"
# Matrix sizes whose cells hold their value as text: the smallest, and the
# most variables one pair grid shows.
_WRITTEN_SIZES = (
    ("two_variables", 2),
    ("at_the_limit", _PlotPairGrid.MAX_PAIR_VARIABLES.value),
)
# Matrix sizes too large for text: one variable above the limit, and 20.
_UNWRITTEN_SIZES = (
    ("one_above_the_limit", _PlotPairGrid.MAX_PAIR_VARIABLES.value + 1),
    ("twenty_variables", 20),
)
# Three variables of which the first two have one label.
_REPEATED_LABELS = ("cost", "cost", "weeks")
# The hover template's directives for a cell's row label and column label.
_ROW_LABEL_DIRECTIVE = "%{customdata[0]}"
_COLUMN_LABEL_DIRECTIVE = "%{customdata[1]}"

# One label per variable of a scenario's curves, which may be more variables
# than a pair grid shows. No label is part of another, of a scenario's name
# or of a curve's name ("marginal", "conditional").
_CURVE_LABELS = (
    "cost",
    "weeks",
    "share",
    "yield",
    "price",
    "demand",
    "rate",
    "stock",
    "volume",
)
# One name per scenario of the largest batch. No name is part of another.
_SCENARIO_NAMES = (
    "base",
    "boom",
    "bust",
    "drought",
    "flood",
    "strike",
    "merger",
    "tariff",
)
# The legend entries of a variable's own curve and of a lone, unnamed scenario.
_MARGINAL_NAME = "marginal"
_CONDITIONAL_NAME = "conditional"
# The color and dash style of the marginal's curve, and of each scenario by
# its position in the batch: the Okabe-Ito palette and a neutral gray, Plotly's
# six named dash styles and three lists of dash lengths.
_MARGINAL_LINE = ("#7F7F7F", "solid")
_SCENARIO_LINES = (
    ("#0072B2", "dash"),
    ("#D55E00", "dot"),
    ("#009E73", "dashdot"),
    ("#CC79A7", "longdash"),
    ("#E69F00", "longdashdot"),
    ("#56B4E9", "12px,3px,3px,3px,3px,3px"),
    ("#000000", "2px,6px"),
    ("#F0E442", "16px,4px,2px,4px,2px,4px"),
)
# Numbers of variables around the wrap: one panel, a short row, a full row,
# one panel into a second row, two full rows and one panel into a third.
_CURVE_GRID_SIZES = (
    ("one_variable", 1),
    ("three_variables", 3),
    ("four_variables", 4),
    ("five_variables", 5),
    ("eight_variables", 8),
    ("nine_variables", 9),
)
# A lone scenario with no name of its own (None), a batch, and the largest
# batch one figure shows.
_BATCH_SIZES = (
    ("one_scenario", None),
    ("three_scenarios", 3),
    ("eight_scenarios", _PlotScenarios.MAX_SCENARIOS.value),
)
_VIEWS_AND_BATCH_SIZES = tuple(
    (f"{view_name}_{batch_name}", view, num_scenarios)
    for view_name, view in _EXACT_VIEWS
    for batch_name, num_scenarios in _BATCH_SIZES
)
_VIEWS_AND_CURVE_GRID_SIZES = tuple(
    (f"{view_name}_{size_name}", view, num_variables)
    for view_name, view in _EXACT_VIEWS
    for size_name, num_variables in _CURVE_GRID_SIZES
)
_VIEWS_FAMILIES_AND_BATCH_SIZES = tuple(
    (f"{view_name}_{family_name}_{batch_name}", view, family, num_scenarios)
    for view_name, view in _EXACT_VIEWS
    for family_name, family in _FAMILIES
    for batch_name, num_scenarios in _BATCH_SIZES
)
# Enough variables that the panels wrap and each mode meets each scenario.
_CURVE_VARIABLES = 5
# How far each scenario's curves sit to the right of the one before it, and
# of the marginal's, so no two curves of a panel hold the same positions.
_SCENARIO_SHIFT = 0.25
# How far from a variable's center its stored lower and upper values sit, and
# how much further for each later scenario. Both lie outside every curve of
# the panel (the marginal's reaches 3 from the center and the last scenario's
# 3 + 8 * 0.25 = 5), so a panel's range must widen to take a mark in.
_MARK_DISTANCE = 6.0
_MARK_STEP = 0.1
# The arguments of a scenario's curves that have one entry per scenario.
_PER_SCENARIO = ("conditional_x", "conditional_y", "modes", "lower", "upper")
# What a trace's ``visible`` is when Plotly does not draw it.
_NOT_DRAWN = (False, "legendonly")

# The data overlaid on a samples view comes from its own random stream, half a
# unit to the right of the samples and twice as spread, so no data value
# equals a sample and a panel that draws one series as the other is told apart.
_DATA_SEED = 20261219
_DATA_SHIFT = 0.5
_DATA_SPREAD = 2.0
# How far right of every sample the data sits in the case that checks data
# outside the samples is still shown: 100 is beyond the samples' spread of a
# few units around each center.
_DATA_FAR_AWAY = 100.0
# The legend names of the samples, of the overlaid data and of a variable's
# density curve.
_MODEL_NAME = "model"
_DATA_NAME = "data"
_DENSITY_NAME = "density"
# Data row counts: one row, fewer rows than the samples, and more rows.
_DATA_ROW_COUNTS = (
    ("one_row", 1),
    ("fewer_rows_than_samples", 7),
    ("more_rows_than_samples", 3 * _NUM_SAMPLES),
)
_GRID_SIZES_AND_ROW_COUNTS = tuple(
    (f"{size_name}_{rows_name}", num_variables, num_rows)
    for size_name, num_variables in _GRID_SIZES
    for rows_name, num_rows in _DATA_ROW_COUNTS
)


def _figures() -> ModuleType:
    """Import the module under test.

    Returns:
        ModuleType: ``metalog_jax.copula._figures``.
    """
    return importlib.import_module("metalog_jax.copula._figures")


def _arrays(num_variables: int, num_samples: int) -> dict[str, Any]:
    """Make the arrays and labels of a samples pair grid.

    Args:
        num_variables: The number of variables k.
        num_samples: The number of samples n.

    Returns:
        dict[str, Any]: ``samples`` (n, k), ``curve_x`` and ``curve_density``
        (k, P), and ``labels`` (k strings): the same values on every call.
    """
    centers = _VARIABLE_SPACING * np.arange(num_variables, dtype=np.float64)
    rng = np.random.default_rng(_SEED)
    samples = centers + rng.standard_normal((num_samples, num_variables))
    offsets = np.linspace(-_CURVE_HALF_WIDTH, _CURVE_HALF_WIDTH, _CURVE_POINTS)
    curve_x = centers[:, None] + offsets
    density = np.exp(-0.5 * offsets**2) / np.sqrt(2.0 * np.pi)
    return {
        "samples": samples,
        "curve_x": curve_x,
        "curve_density": np.tile(density, (num_variables, 1)),
        "labels": _LABELS[:num_variables],
    }


def _samples_figure(
    num_variables: int,
    num_samples: int = _NUM_SAMPLES,
    *,
    family: CopulaFamily = CopulaFamily.EMPIRICAL_BETA,
    scale: CopulaPlotScale = CopulaPlotScale.DATA,
) -> tuple[go.Figure, dict[str, Any]]:
    """Build a samples pair grid from arrays made here.

    Args:
        num_variables: The number of variables k.
        num_samples: The number of samples n.
        family: The copula family the title names.
        scale: The scale the title names.

    Returns:
        tuple[go.Figure, dict[str, Any]]: The figure, and the arrays and
        labels it was built from.
    """
    arrays = _arrays(num_variables, num_samples)
    figure = _figures().samples_pair_grid(**arrays, family=family, scale=scale)
    return figure, arrays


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


def _pair_positions(num_variables: int) -> list[tuple[int, int]]:
    """List the pair panels of a grid.

    Args:
        num_variables: The number of variables k.

    Returns:
        list[tuple[int, int]]: Every (row, column) below the diagonal.
    """
    return [(row, column) for row in range(num_variables) for column in range(row)]


def _range_source(figure: go.Figure, axis_id: str) -> tuple[float, ...] | str:
    """Say where an axis gets its range from.

    Args:
        figure: The figure.
        axis_id: The axis' ID.

    Returns:
        tuple[float, ...] | str: The explicit range of the axis this one
        follows through ``matches`` (itself, when it matches none), or that
        axis' ID when its range is left to Plotly.
    """
    followed = {axis_id}
    while (matched := _layout_axis(figure, axis_id).matches) not in (None, *followed):
        axis_id = matched
        followed.add(axis_id)
    explicit = _layout_axis(figure, axis_id).range
    return axis_id if explicit is None else tuple(explicit)


def _variable_axes(
    panels: dict[tuple[int, int], list[Any]], variable: int
) -> list[str]:
    """List the axes that show one variable.

    Args:
        panels: The figure's traces by panel.
        variable: The variable's position.

    Returns:
        list[str]: The horizontal axis of every panel in the variable's
        column and the vertical axis of every pair panel in its row.
    """
    axes = []
    for (row, column), traces in panels.items():
        if column == variable:
            axes.append(_axis_id(traces[0], "x"))
        if row == variable and column < row:
            axes.append(_axis_id(traces[0], "y"))
    return axes


def _exact_arrays(view: CopulaPlotOptions, num_variables: int) -> dict[str, Any]:
    """Make the arrays and labels of a density, cumulative or survival grid.

    The values are arbitrary numbers, not a distribution's: the figure draws
    what it is given. Each pair's two orders are transposes of one another,
    and no pair's values are symmetric, so a panel drawn with its axes swapped
    is told apart.

    Args:
        view: The plot type: its values sit in cells or at grid lines.
        num_variables: The number of variables k.

    Returns:
        dict[str, Any]: ``lines`` (k, G + 1), unequally spaced and different
        for each variable; ``values`` (k, k, G, G) for the density view and
        (k, k, G + 1, G + 1) otherwise; ``curve_x`` and ``curve_y`` (k, P);
        and ``labels`` (k strings): the same values on every call.
    """
    samples_arrays = _arrays(num_variables, _NUM_SAMPLES)
    positions = np.arange(num_variables, dtype=np.float64)
    steps = np.linspace(0.0, 1.0, _RESOLUTION + 1) ** 2
    widths = 1.0 + _LINE_STRETCH * positions
    lines = _VARIABLE_SPACING * positions[:, None] + widths[:, None] * steps
    size = _RESOLUTION if view is CopulaPlotOptions.PDF else _RESOLUTION + 1
    rng = np.random.default_rng(_SEED)
    values = rng.random((num_variables, num_variables, size, size))
    for row, column in _pair_positions(num_variables):
        values[row, column] = values[column, row].T
    return {
        "lines": lines,
        "values": values,
        "curve_x": samples_arrays["curve_x"],
        "curve_y": samples_arrays["curve_density"],
        "labels": samples_arrays["labels"],
    }


def _exact_figure(
    view: CopulaPlotOptions,
    num_variables: int,
    *,
    family: CopulaFamily = CopulaFamily.EMPIRICAL_BETA,
    scale: CopulaPlotScale = CopulaPlotScale.DATA,
) -> tuple[go.Figure, dict[str, Any]]:
    """Build a density, cumulative or survival pair grid from arrays made here.

    Args:
        view: The plot type.
        num_variables: The number of variables k.
        family: The copula family the title names.
        scale: The scale the title names.

    Returns:
        tuple[go.Figure, dict[str, Any]]: The figure, and the arrays and
        labels it was built from.
    """
    arrays = _exact_arrays(view, num_variables)
    figure = _figures().exact_pair_grid(view=view, **arrays, family=family, scale=scale)
    return figure, arrays


def _dependence_arrays(num_variables: int) -> dict[str, Any]:
    """Make the matrix and labels of a dependence figure.

    Args:
        num_variables: The number of variables k.

    Returns:
        dict[str, Any]: ``tau`` (k, k), symmetric with a unit diagonal and
        every other entry strictly between -1 and 1 and of either sign; and
        ``labels`` (k distinct strings): the same values on every call.
    """
    rng = np.random.default_rng(_SEED)
    upper = np.triu(rng.uniform(-1.0, 1.0, (num_variables, num_variables)), 1)
    tau = upper + upper.T + np.eye(num_variables)
    return {"tau": tau, "labels": [f"variable {i}" for i in range(num_variables)]}


def _dependence_figure(
    num_variables: int, family: CopulaFamily = CopulaFamily.STUDENT_T
) -> tuple[go.Figure, dict[str, Any]]:
    """Build a dependence matrix from arrays made here.

    Args:
        num_variables: The number of variables k.
        family: The copula family the title names.

    Returns:
        tuple[go.Figure, dict[str, Any]]: The figure, and the matrix and
        labels it was built from.
    """
    arrays = _dependence_arrays(num_variables)
    return _figures().dependence_matrix(**arrays, family=family), arrays


def _axis_labels(figure: go.Figure) -> tuple[list[str], list[str]]:
    """Read the labels a dependence matrix shows along its two axes.

    Args:
        figure: A dependence figure.

    Returns:
        tuple[list[str], list[str]]: The horizontal axis' labels and the
        vertical axis' labels, each ordered by the position its tick marks:
        entry ``i`` labels column ``i`` or row ``i`` of the matrix.
    """
    labels = []
    for axis in (figure.layout.xaxis, figure.layout.yaxis):
        by_position = dict(zip(axis.tickvals, axis.ticktext, strict=True))
        labels.append([by_position[position] for position in sorted(by_position)])
    return labels[0], labels[1]


def _hover_labels(heat_map: Any, row: int, column: int) -> list[str]:
    """Read the two labels a cell's hover text shows.

    Args:
        heat_map: A dependence figure's heat map.
        row: The cell's row in the matrix.
        column: The cell's column in the matrix.

    Returns:
        list[str]: What the hover template's row label directive and column
        label directive are filled with at that cell, in that order.
    """
    return list(heat_map.customdata[row][column])


def _named_colorscale(name: str) -> tuple[Any, ...]:
    """Spell out one of Plotly's named color scales.

    Args:
        name: The color scale's name, for example ``"Viridis"``.

    Returns:
        tuple[Any, ...]: The scale as a figure stores it once it is set by
        name: (position, color) pairs from 0 to 1.
    """
    return go.layout.Coloraxis(colorscale=name).colorscale


def _conditions(num_scenarios: int, centers: np.ndarray) -> dict[str, np.ndarray]:
    """Make the modes and stored values of a batch of scenarios.

    Variable ``i`` of scenario ``s`` takes the modes in turn by ``s + i``, so
    a variable is fixed in one scenario and not in the next. Every entry of
    ``lower`` and ``upper`` starts as a finite number that differs by scenario
    and by variable, also where the mode ignores it, so a mark drawn from an
    ignored entry is seen. The intervals then take turns at having both ends
    finite, no lower end, no upper end and no end at all.

    Args:
        num_scenarios: The number of scenarios S.
        centers: Each variable's center, shape (k,).

    Returns:
        dict[str, np.ndarray]: ``modes`` (S, k) integers, and ``lower`` and
        ``upper`` (S, k) float64.
    """
    scenarios = np.arange(num_scenarios)[:, None]
    variables = np.arange(centers.size)[None, :]
    cycle = np.array([mode.value for mode in ConditionMode])
    modes = cycle[(scenarios + variables) % cycle.size]
    reach = _MARK_DISTANCE + _MARK_STEP * scenarios
    lower = centers - reach
    upper = centers + reach
    interval = modes == ConditionMode.INTERVAL.value
    ends = (scenarios + variables // cycle.size) % 4
    lower[interval & np.isin(ends, (1, 3))] = -np.inf
    upper[interval & np.isin(ends, (2, 3))] = np.inf
    return {"modes": modes, "lower": lower, "upper": upper}


def _scenario_arrays(num_variables: int, num_scenarios: int) -> dict[str, Any]:
    """Make the arrays and labels of a figure of scenarios' curves.

    The numbers are arbitrary, not a distribution's: the figure draws what it
    is given. No two curves of a panel hold the same positions or heights.

    Args:
        num_variables: The number of variables k.
        num_scenarios: The number of scenarios S.

    Returns:
        dict[str, Any]: ``marginal_x`` and ``marginal_y`` (k, P),
        ``conditional_x`` and ``conditional_y`` (S, k, P), ``modes``,
        ``lower`` and ``upper`` (S, k), and ``labels`` (k strings): the same
        values on every call.
    """
    centers = _VARIABLE_SPACING * np.arange(num_variables, dtype=np.float64)
    offsets = np.linspace(-_CURVE_HALF_WIDTH, _CURVE_HALF_WIDTH, _CURVE_POINTS)
    marginal_x = centers[:, None] + offsets
    density = np.exp(-0.5 * offsets**2) / np.sqrt(2.0 * np.pi)
    marginal_y = np.tile(density, (num_variables, 1))
    positions = np.arange(1.0, num_scenarios + 1.0)[:, None, None]
    return {
        "marginal_x": marginal_x,
        "marginal_y": marginal_y,
        "conditional_x": marginal_x + _SCENARIO_SHIFT * positions,
        "conditional_y": marginal_y * (1.0 + positions),
        **_conditions(num_scenarios, centers),
        "labels": _CURVE_LABELS[:num_variables],
    }


def _scenario_figure(
    view: CopulaPlotOptions,
    num_variables: int,
    num_scenarios: int | None = None,
    *,
    family: CopulaFamily = CopulaFamily.EMPIRICAL_BETA,
) -> tuple[go.Figure, dict[str, Any], list[str]]:
    """Build a figure of scenarios' curves from arrays made here.

    Args:
        view: The plot type.
        num_variables: The number of variables k.
        num_scenarios: The number of scenarios of a batch, each given a name,
            or None for a lone scenario that is given none.
        family: The copula family the title names.

    Returns:
        tuple[go.Figure, dict[str, Any], list[str]]: The figure, the arrays
        and labels it was built from, and the name each scenario's legend
        entry must have, in the batch's order.
    """
    if num_scenarios is None:
        arrays = _scenario_arrays(num_variables, 1)
        names = [_CONDITIONAL_NAME]
        given = {}
    else:
        arrays = _scenario_arrays(num_variables, num_scenarios)
        names = list(_SCENARIO_NAMES[:num_scenarios])
        given = {"scenario_labels": names}
    figure = _figures().scenario_curves(view=view, **arrays, family=family, **given)
    return figure, arrays, names


def _one_scenario(arrays: dict[str, Any], position: int) -> dict[str, Any]:
    """Cut one scenario out of a batch's arrays.

    Args:
        arrays: The arrays and labels of a batch.
        position: The scenario's position in the batch.

    Returns:
        dict[str, Any]: The same arrays and labels with that scenario alone
        along the scenarios' axis, which keeps its length of 1.
    """
    alone = slice(position, position + 1)
    return {
        name: value[alone] if name in _PER_SCENARIO else value
        for name, value in arrays.items()
    }


def _curve_panels(figure: go.Figure, num_variables: int) -> list[list[Any]]:
    """List the traces of each variable's panel in a figure of curves.

    Args:
        figure: A figure of scenarios' curves.
        num_variables: The number of variables k.

    Returns:
        list[list[Any]]: Entry ``i`` holds the traces, in the figure's order,
        of the panel variable ``i`` must have: the panels fill each row from
        the left, the documented number across, and the rows from the top.
    """
    panels = _panels(figure)
    across = _PlotScenarios.SCENARIO_COLUMNS.value
    return [panels[divmod(variable, across)] for variable in range(num_variables)]


def _is_mark(trace: Any) -> bool:
    """Say whether a line trace is a mark: a line at one horizontal position.

    Args:
        trace: A line trace of a figure of scenarios' curves.

    Returns:
        bool: True when all its points have one horizontal position. Every
        curve made here has distinct positions.
    """
    return np.unique(np.asarray(trace.x, dtype=np.float64)).size == 1


def _scenario_traces(traces: list[Any], name: str) -> tuple[list[Any], list[Any]]:
    """Split one scenario's traces in a panel into its curves and its marks.

    Args:
        traces: A panel's traces.
        name: The scenario's name.

    Returns:
        tuple[list[Any], list[Any]]: The traces with that name that are
        curves, and those that are marks, each in the panel's order.
    """
    own = [trace for trace in traces if trace.name == name]
    curves = [trace for trace in own if not _is_mark(trace)]
    marks = [trace for trace in own if _is_mark(trace)]
    return curves, marks


def _stored_marks(arrays: dict[str, Any], scenario: int, variable: int) -> list[float]:
    """List where a scenario's marks belong in a variable's panel.

    Args:
        arrays: The arrays a figure of scenarios' curves was built from.
        scenario: The scenario's position in the batch.
        variable: The variable's position.

    Returns:
        list[float]: The fixed value of an ``EQUAL`` variable, the finite ends
        of an ``INTERVAL`` variable in increasing order, and nothing for a
        ``FREE`` variable.
    """
    mode = arrays["modes"][scenario, variable]
    lower = float(arrays["lower"][scenario, variable])
    upper = float(arrays["upper"][scenario, variable])
    if mode == ConditionMode.EQUAL.value:
        return [lower]
    if mode == ConditionMode.INTERVAL.value:
        return [end for end in (lower, upper) if np.isfinite(end)]
    return []


def _line(trace: Any) -> tuple[str, str]:
    """Read the color and dash style of a line trace.

    Args:
        trace: A line trace.

    Returns:
        tuple[str, str]: The line's color and its dash style, as stored.
    """
    return trace.line.color, trace.line.dash


def _legend_names(figure: go.Figure) -> list[str]:
    """List a figure's legend entries.

    Args:
        figure: The figure.

    Returns:
        list[str]: The name of every trace that has a legend entry, in the
        figure's trace order, which is the legend's.
    """
    return [trace.name for trace in figure.data if trace.showlegend is not False]


def _extent(traces: list[Any], letter: str) -> tuple[float, float]:
    """Find the span of some traces along one direction.

    Args:
        traces: One trace or more.
        letter: ``"x"`` for the horizontal direction, ``"y"`` for the vertical.

    Returns:
        tuple[float, float]: The lowest and the highest coordinate.
    """
    values = np.concatenate(
        [np.asarray(trace[letter], dtype=np.float64) for trace in traces]
    )
    return float(values.min()), float(values.max())


def _data_rows(
    num_variables: int, num_rows: int, *, offset: float = _DATA_SHIFT
) -> np.ndarray:
    """Make the data overlaid on a samples pair grid.

    Args:
        num_variables: The number of variables k.
        num_rows: The number of data rows m.
        offset: How far right of each variable's center its data is centered.

    Returns:
        np.ndarray: Float64 of shape (m, k), the same values on every call.
    """
    centers = _VARIABLE_SPACING * np.arange(num_variables, dtype=np.float64)
    rng = np.random.default_rng(_DATA_SEED)
    spread = _DATA_SPREAD * rng.standard_normal((num_rows, num_variables))
    return centers + offset + spread


def _overlay_figure(
    num_variables: int,
    num_rows: int,
    num_samples: int = _NUM_SAMPLES,
    *,
    offset: float = _DATA_SHIFT,
) -> tuple[go.Figure, dict[str, Any], np.ndarray]:
    """Build a samples pair grid with data overlaid, from arrays made here.

    Args:
        num_variables: The number of variables k.
        num_rows: The number of data rows m.
        num_samples: The number of samples n.
        offset: How far right of each variable's center its data is centered.

    Returns:
        tuple[go.Figure, dict[str, Any], np.ndarray]: The figure, the arrays
        and labels of the samples, and the data.
    """
    arrays = _arrays(num_variables, num_samples)
    data = _data_rows(num_variables, num_rows, offset=offset)
    figure = _figures().samples_pair_grid(
        **arrays,
        family=CopulaFamily.EMPIRICAL_BETA,
        scale=CopulaPlotScale.DATA,
        data=data,
    )
    return figure, arrays, data


def _marker(trace: Any) -> tuple[str, str]:
    """Read a scatter's marker.

    Args:
        trace: A scatter of points.

    Returns:
        tuple[str, str]: Its marker's symbol and color.
    """
    return trace.marker.symbol, trace.marker.color


class SamplesPairGridTest(parameterized.TestCase):
    """``samples_pair_grid`` lays samples and density curves out as a pair grid."""

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_panels_are_the_diagonal_and_the_pairs_below_it(self, num_variables):
        """K variables give k diagonal panels and k(k - 1)/2 pair panels below."""
        figure, _ = _samples_figure(num_variables)

        panels = _panels(figure)

        pairs = [panel for panel in panels if panel[0] != panel[1]]
        diagonal = [panel for panel in panels if panel[0] == panel[1]]
        self.assertLen(pairs, num_variables * (num_variables - 1) // 2)
        self.assertCountEqual(pairs, _pair_positions(num_variables))
        self.assertCountEqual(diagonal, [(i, i) for i in range(num_variables)])

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_pair_panel_holds_its_two_variables_samples(self, num_variables):
        """Panel (r, c) plots every sample: variable c across, variable r up."""
        figure, arrays = _samples_figure(num_variables)

        panels = _panels(figure)

        for row, column in _pair_positions(num_variables):
            (scatter,) = panels[row, column]
            self.assertIsInstance(scatter, go.Scatter)
            self.assertEqual(scatter.mode, "markers")
            np.testing.assert_array_equal(scatter.x, arrays["samples"][:, column])
            np.testing.assert_array_equal(scatter.y, arrays["samples"][:, row])

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_variable_has_one_range_on_every_axis_that_shows_it(self, num_variables):
        """A variable's axes all take their range from one place."""
        figure, _ = _samples_figure(num_variables)

        panels = _panels(figure)

        for variable in range(num_variables):
            axes = _variable_axes(panels, variable)
            self.assertLen(axes, num_variables)
            sources = {_range_source(figure, axis_id) for axis_id in axes}
            self.assertLen(sources, 1, msg=f"variable {variable}: {sources}")

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_every_axis_that_shows_a_variable_has_its_label(self, num_variables):
        """Inner axes are titled too, not only the grid's outer edge."""
        figure, arrays = _samples_figure(num_variables)
        labels = arrays["labels"]

        panels = _panels(figure)

        for (row, column), traces in panels.items():
            x_axis = _layout_axis(figure, _axis_id(traces[0], "x"))
            self.assertEqual(x_axis.title.text, labels[column])
            if column < row:
                y_axis = _layout_axis(figure, _axis_id(traces[0], "y"))
                self.assertEqual(y_axis.title.text, labels[row])

    @parameterized.named_parameters(
        (
            "empirical_beta_own_scales",
            CopulaFamily.EMPIRICAL_BETA,
            CopulaPlotScale.DATA,
        ),
        (
            "empirical_beta_copula_scale",
            CopulaFamily.EMPIRICAL_BETA,
            CopulaPlotScale.COPULA,
        ),
        ("student_t_own_scales", CopulaFamily.STUDENT_T, CopulaPlotScale.DATA),
        ("student_t_copula_scale", CopulaFamily.STUDENT_T, CopulaPlotScale.COPULA),
    )
    def test_title_names_the_view_the_family_and_the_scale(self, family, scale):
        """The title holds the fixed phrase of each, and of no other."""
        figure, _ = _samples_figure(3, family=family, scale=scale)

        title = figure.layout.title.text

        self.assertIn(_SAMPLES_PHRASE, title)
        for member, phrase in _FAMILY_PHRASES.items():
            self.assertEqual(phrase in title, member is family, msg=title)
        for member, phrase in _SCALE_PHRASES.items():
            self.assertEqual(phrase in title, member is scale, msg=title)

    @parameterized.named_parameters(
        ("one_pair_at_the_limit", 2, 0, go.Scatter),
        ("one_pair_one_point_above", 2, 1, go.Scattergl),
        ("three_pairs_largest_sample_within", 3, 0, go.Scatter),
        ("three_pairs_smallest_sample_above", 3, 1, go.Scattergl),
    )
    def test_scatters_switch_to_webgl_above_the_point_limit(
        self, num_variables, extra_samples, trace_type
    ):
        """Every scatter is WebGL once the pair panels hold too many points."""
        num_pairs = num_variables * (num_variables - 1) // 2
        limit = _PlotPairGrid.WEBGL_POINTS.value
        # The largest sample whose points over all pair panels stay within the
        # limit, plus 0 or 1 sample: one pair gives 20,000 and 20,001 points,
        # three pairs 3 * 6,666 = 19,998 and 3 * 6,667 = 20,001.
        num_samples = limit // num_pairs + extra_samples
        self.assertEqual(num_samples * num_pairs > limit, trace_type is go.Scattergl)
        figure, arrays = _samples_figure(num_variables, num_samples)

        panels = _panels(figure)

        for row, column in _pair_positions(num_variables):
            (scatter,) = panels[row, column]
            self.assertIs(type(scatter), trace_type)
            np.testing.assert_array_equal(scatter.x, arrays["samples"][:, column])
            np.testing.assert_array_equal(scatter.y, arrays["samples"][:, row])

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_diagonal_panel_is_a_density_histogram_under_the_curve(self, num_variables):
        """Each diagonal holds the raw samples' histogram, then the curve."""
        figure, arrays = _samples_figure(num_variables)

        panels = _panels(figure)

        for variable in range(num_variables):
            histogram, curve = panels[variable, variable]
            self.assertIsInstance(histogram, go.Histogram)
            self.assertEqual(histogram.histnorm, "probability density")
            np.testing.assert_array_equal(histogram.x, arrays["samples"][:, variable])
            self.assertIsNone(histogram.y)
            self.assertIsInstance(curve, (go.Scatter, go.Scattergl))
            self.assertEqual(curve.mode, "lines")
            np.testing.assert_array_equal(curve.x, arrays["curve_x"][variable])
            np.testing.assert_array_equal(curve.y, arrays["curve_density"][variable])

    def test_figure_has_no_color_bar(self):
        """Nothing in a samples view is color-mapped, so no color bar is drawn."""
        figure, _ = _samples_figure(3)

        self.assertNotIn("coloraxis", figure.to_dict()["layout"])
        for trace in figure.data:
            self.assertIsNone(trace.marker.showscale)
            self.assertIsNone(trace.marker.coloraxis)

    def test_point_hover_gives_both_labels_both_values_and_the_series(self):
        """A point's hover names its two variables, their values and its series."""
        figure, arrays = _samples_figure(3)
        labels = arrays["labels"]

        panels = _panels(figure)

        names = set()
        for row, column in _pair_positions(3):
            (scatter,) = panels[row, column]
            hover = scatter.hovertemplate
            self.assertIn(labels[column], hover)
            self.assertIn(labels[row], hover)
            self.assertRegex(hover, r"%\{x[:}]")
            self.assertRegex(hover, r"%\{y[:}]")
            self.assertTrue(scatter.name)
            self.assertIn(scatter.name, hover)
            names.add(scatter.name)
        self.assertLen(names, 1, msg="the pair panels show one series")

    def test_curve_hover_gives_the_label_both_numbers_and_the_curve_name(self):
        """A curve's hover names its variable, the value, the density and itself."""
        figure, arrays = _samples_figure(3)

        panels = _panels(figure)

        for variable, label in enumerate(arrays["labels"]):
            _, curve = panels[variable, variable]
            hover = curve.hovertemplate
            self.assertIn(label, hover)
            self.assertRegex(hover, r"%\{x[:}]")
            self.assertRegex(hover, r"%\{y[:}]")
            self.assertTrue(curve.name)
            self.assertIn(curve.name, hover)

    def test_histogram_hover_is_plotlys_default(self):
        """A histogram sets no hover text of its own."""
        figure, _ = _samples_figure(3)

        panels = _panels(figure)

        for variable in range(3):
            histogram, _ = panels[variable, variable]
            self.assertIsNone(histogram.hovertemplate)
            self.assertIsNone(histogram.hoverinfo)
            self.assertIsNone(histogram.hovertext)

    @parameterized.named_parameters(
        ("svg_scatters", _NUM_SAMPLES),
        ("webgl_scatters", _PlotPairGrid.WEBGL_POINTS.value),
    )
    def test_equal_inputs_give_equal_figures(self, num_samples):
        """Two calls with equal arrays give two figures with one ``to_dict()``."""
        first, _ = _samples_figure(3, num_samples)
        second, _ = _samples_figure(3, num_samples)

        self.assertIsNot(first, second)
        np.testing.assert_equal(second.to_dict(), first.to_dict())
        for trace in first.data:
            self.assertIsNone(trace.uid, msg="a generated ID differs by call")


class ExactPairGridTest(parameterized.TestCase):
    """``exact_pair_grid`` draws cells or contours, and a curve per variable."""

    @parameterized.named_parameters(*_EXACT_VIEWS_AND_SIZES)
    def test_panels_are_the_diagonal_and_the_pairs_below_it(self, view, num_variables):
        """K variables give k diagonal panels and k(k - 1)/2 pair panels below."""
        figure, _ = _exact_figure(view, num_variables)

        panels = _panels(figure)

        expected = _pair_positions(num_variables)
        expected += [(i, i) for i in range(num_variables)]
        self.assertCountEqual(panels, expected)

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_density_pair_panel_is_a_heat_map_between_the_grid_lines(
        self, num_variables
    ):
        """Panel (r, c) has G by G cells whose edges are the two variables' lines."""
        figure, arrays = _exact_figure(CopulaPlotOptions.PDF, num_variables)

        panels = _panels(figure)

        for row, column in _pair_positions(num_variables):
            (heat_map,) = panels[row, column]
            self.assertIs(type(heat_map), go.Heatmap)
            self.assertEqual(np.shape(heat_map.z), (_RESOLUTION, _RESOLUTION))
            # One more edge than cells along each axis: Plotly then draws each
            # cell between two neighboring edges, whatever their spacing.
            np.testing.assert_array_equal(heat_map.x, arrays["lines"][column])
            np.testing.assert_array_equal(heat_map.y, arrays["lines"][row])
            # Plotly's z is indexed [vertical][horizontal]: variable r first.
            np.testing.assert_array_equal(heat_map.z, arrays["values"][row, column])

    @parameterized.named_parameters(
        (f"{view_name}_{size_name}", view, num_variables)
        for view_name, view in _CONTOUR_VIEWS
        for size_name, num_variables in _GRID_SIZES
    )
    def test_probability_pair_panel_is_a_contour_on_the_grid_lines(
        self, view, num_variables
    ):
        """Panel (r, c) has a value at each crossing of the two variables' lines."""
        figure, arrays = _exact_figure(view, num_variables)

        panels = _panels(figure)

        for row, column in _pair_positions(num_variables):
            (contour,) = panels[row, column]
            self.assertIs(type(contour), go.Contour)
            self.assertEqual(np.shape(contour.z), (_RESOLUTION + 1, _RESOLUTION + 1))
            np.testing.assert_array_equal(contour.x, arrays["lines"][column])
            np.testing.assert_array_equal(contour.y, arrays["lines"][row])
            # Plotly's z is indexed [vertical][horizontal]: variable r first.
            np.testing.assert_array_equal(contour.z, arrays["values"][row, column])

    @parameterized.named_parameters(*_EXACT_VIEWS_AND_SIZES)
    def test_diagonal_panel_is_the_variables_curve_alone(self, view, num_variables):
        """Each diagonal holds one curve as given, and no histogram."""
        figure, arrays = _exact_figure(view, num_variables)

        panels = _panels(figure)

        for variable in range(num_variables):
            (curve,) = panels[variable, variable]
            self.assertIsInstance(curve, (go.Scatter, go.Scattergl))
            self.assertEqual(curve.mode, "lines")
            np.testing.assert_array_equal(curve.x, arrays["curve_x"][variable])
            np.testing.assert_array_equal(curve.y, arrays["curve_y"][variable])

    @parameterized.named_parameters(*_EXACT_VIEWS_AND_SIZES)
    def test_variable_has_one_range_on_every_axis_that_shows_it(
        self, view, num_variables
    ):
        """A variable's axes all take their range from one place."""
        figure, _ = _exact_figure(view, num_variables)

        panels = _panels(figure)

        for variable in range(num_variables):
            axes = _variable_axes(panels, variable)
            self.assertLen(axes, num_variables)
            sources = {_range_source(figure, axis_id) for axis_id in axes}
            self.assertLen(sources, 1, msg=f"variable {variable}: {sources}")

    @parameterized.named_parameters(*_EXACT_VIEWS_AND_SIZES)
    def test_every_axis_that_shows_a_variable_has_its_label(self, view, num_variables):
        """Inner axes are titled too, not only the grid's outer edge."""
        figure, arrays = _exact_figure(view, num_variables)
        labels = arrays["labels"]

        panels = _panels(figure)

        for (row, column), traces in panels.items():
            x_axis = _layout_axis(figure, _axis_id(traces[0], "x"))
            self.assertEqual(x_axis.title.text, labels[column])
            if column < row:
                y_axis = _layout_axis(figure, _axis_id(traces[0], "y"))
                self.assertEqual(y_axis.title.text, labels[row])

    @parameterized.named_parameters(
        (f"{view_name}_{family_name}_{scale.name.lower()}", view, family, scale)
        for view_name, view in _EXACT_VIEWS
        for family_name, family in _FAMILIES
        for scale in CopulaPlotScale
    )
    def test_title_names_the_view_the_family_and_the_scale(self, view, family, scale):
        """The title holds the fixed phrase of each, and of no other."""
        figure, _ = _exact_figure(view, 3, family=family, scale=scale)

        title = figure.layout.title.text

        self.assertNotIn(_SAMPLES_PHRASE, title)
        for member, phrase in _VIEW_PHRASES.items():
            self.assertEqual(phrase in title, member is view, msg=title)
        for member, phrase in _FAMILY_PHRASES.items():
            self.assertEqual(phrase in title, member is family, msg=title)
        for member, phrase in _SCALE_PHRASES.items():
            self.assertEqual(phrase in title, member is scale, msg=title)

    @parameterized.named_parameters(*_EXACT_VIEWS_AND_SIZES)
    def test_pair_panels_share_one_viridis_color_axis(self, view, num_variables):
        """Every pair panel is colored by the layout's one color axis."""
        figure, _ = _exact_figure(view, num_variables)

        panels = _panels(figure)

        layout = figure.to_dict()["layout"]
        color_axes = [key for key in layout if key.startswith("coloraxis")]
        self.assertEqual(color_axes, ["coloraxis"])
        self.assertEqual(
            figure.layout.coloraxis.colorscale, _named_colorscale("Viridis")
        )
        for position in _pair_positions(num_variables):
            (trace,) = panels[position]
            self.assertEqual(trace.coloraxis, "coloraxis")
            self.assertIsNone(trace.colorscale, msg="a scale of the trace's own")
        for variable in range(num_variables):
            (curve,) = panels[variable, variable]
            self.assertIsNone(curve.marker.coloraxis)
            self.assertIsNone(curve.marker.showscale)

    @parameterized.named_parameters(*_EXACT_VIEWS)
    def test_color_bar_is_shown_once_and_names_the_plotted_number(self, view):
        """The shared color axis draws the figure's color bar, titled by view."""
        figure, _ = _exact_figure(view, 3)

        color_axis = figure.layout.coloraxis

        self.assertIsNot(color_axis.showscale, False)
        bar_title = color_axis.colorbar.title.text
        self.assertTrue(bar_title)
        for member, phrase in _VIEW_PHRASES.items():
            named = phrase.lower() in bar_title.lower()
            self.assertEqual(named, member is view, msg=bar_title)

    @parameterized.named_parameters(*_EXACT_VIEWS)
    def test_pair_panel_hover_gives_both_labels_the_position_and_the_value(self, view):
        """A cell's or contour's hover names its variables, where and how much."""
        figure, arrays = _exact_figure(view, 3)
        labels = arrays["labels"]

        panels = _panels(figure)

        for row, column in _pair_positions(3):
            (trace,) = panels[row, column]
            hover = trace.hovertemplate
            self.assertIn(labels[column], hover)
            self.assertIn(labels[row], hover)
            self.assertRegex(hover, r"%\{x[:}]")
            self.assertRegex(hover, r"%\{y[:}]")
            self.assertRegex(hover, r"%\{z[:}]")

    @parameterized.named_parameters(*_EXACT_VIEWS)
    def test_curve_hover_gives_the_label_both_numbers_and_the_curve_name(self, view):
        """A curve's hover names its variable, the value, the number and itself."""
        figure, arrays = _exact_figure(view, 3)

        panels = _panels(figure)

        for variable, label in enumerate(arrays["labels"]):
            (curve,) = panels[variable, variable]
            hover = curve.hovertemplate
            self.assertIn(label, hover)
            self.assertRegex(hover, r"%\{x[:}]")
            self.assertRegex(hover, r"%\{y[:}]")
            self.assertTrue(curve.name)
            self.assertIn(curve.name, hover)

    @parameterized.named_parameters(*_EXACT_VIEWS)
    def test_equal_inputs_give_equal_figures(self, view):
        """Two calls with equal arrays give two figures with one ``to_dict()``."""
        first, _ = _exact_figure(view, 3)
        second, _ = _exact_figure(view, 3)

        self.assertIsNot(first, second)
        np.testing.assert_equal(second.to_dict(), first.to_dict())
        for trace in first.data:
            self.assertIsNone(trace.uid, msg="a generated ID differs by call")


class DependenceMatrixTest(parameterized.TestCase):
    """``dependence_matrix`` draws every pair's Kendall's tau as one heat map."""

    @parameterized.named_parameters(*_WRITTEN_SIZES, *_UNWRITTEN_SIZES)
    def test_figure_is_one_heat_map_of_the_matrix_by_label(self, num_variables):
        """The matrix is one trace, with the labels along both axes."""
        figure, arrays = _dependence_figure(num_variables)

        (heat_map,) = figure.data
        across, down = _axis_labels(figure)

        self.assertIs(type(heat_map), go.Heatmap)
        np.testing.assert_array_equal(heat_map.z, arrays["tau"])
        np.testing.assert_array_equal(heat_map.x, np.arange(num_variables))
        np.testing.assert_array_equal(heat_map.y, np.arange(num_variables))
        self.assertSequenceEqual(across, arrays["labels"])
        self.assertSequenceEqual(down, arrays["labels"])

    def test_variables_with_one_label_keep_their_own_rows_and_columns(self):
        """Two of three variables share a label: the matrix is still 3 by 3."""
        arrays = _dependence_arrays(len(_REPEATED_LABELS))
        arrays["labels"] = list(_REPEATED_LABELS)

        figure = _figures().dependence_matrix(**arrays, family=CopulaFamily.STUDENT_T)

        (heat_map,) = figure.data
        across, down = _axis_labels(figure)
        self.assertLen(set(heat_map.x), len(_REPEATED_LABELS))
        self.assertLen(set(heat_map.y), len(_REPEATED_LABELS))
        np.testing.assert_array_equal(heat_map.z, arrays["tau"])
        self.assertSequenceEqual(across, _REPEATED_LABELS)
        self.assertSequenceEqual(down, _REPEATED_LABELS)
        for row, row_label in enumerate(_REPEATED_LABELS):
            for column, column_label in enumerate(_REPEATED_LABELS):
                self.assertSequenceEqual(
                    _hover_labels(heat_map, row, column),
                    [row_label, column_label],
                    msg=f"row {row}, column {column}",
                )

    def test_rows_run_from_the_top(self):
        """The first variable's row is the top one, so the diagonal starts top left."""
        figure, _ = _dependence_figure(3)

        self.assertEqual(figure.layout.yaxis.autorange, "reversed")
        self.assertIsNone(figure.layout.xaxis.autorange)

    @parameterized.named_parameters(*_WRITTEN_SIZES, *_UNWRITTEN_SIZES)
    def test_colors_diverge_on_a_scale_fixed_from_minus_one_to_one(self, num_variables):
        """The red-to-blue scale spans [-1, 1] whatever values the matrix holds."""
        figure, _ = _dependence_figure(num_variables)

        (heat_map,) = figure.data

        self.assertEqual(heat_map.colorscale, _named_colorscale("RdBu"))
        self.assertEqual(heat_map.zmin, -1)
        self.assertEqual(heat_map.zmax, 1)

    def test_color_bar_names_kendalls_tau(self):
        """The matrix' color bar is shown and labelled with what it measures."""
        figure, _ = _dependence_figure(3)

        (heat_map,) = figure.data

        self.assertIsNot(heat_map.showscale, False)
        self.assertIn(_DEPENDENCE_PHRASE, heat_map.colorbar.title.text)

    @parameterized.named_parameters(*_WRITTEN_SIZES)
    def test_each_value_is_written_to_two_decimals_up_to_the_limit(self, num_variables):
        """With at most 8 variables every cell shows its value, like 0.47."""
        figure, _ = _dependence_figure(num_variables)

        (heat_map,) = figure.data

        self.assertEqual(heat_map.texttemplate, _TWO_DECIMALS)

    @parameterized.named_parameters(*_UNWRITTEN_SIZES)
    def test_no_value_is_written_above_the_limit(self, num_variables):
        """With more than 8 variables the cells are too small to hold text."""
        figure, _ = _dependence_figure(num_variables)

        (heat_map,) = figure.data

        self.assertIsNone(heat_map.texttemplate)
        self.assertIsNone(heat_map.text)

    @parameterized.named_parameters(*_WRITTEN_SIZES, *_UNWRITTEN_SIZES)
    def test_every_cell_has_hover_text_with_its_pair_and_its_value(self, num_variables):
        """One hover template serves all cells: both labels and the value.

        The labels come from each cell's ``customdata`` and never from the
        axes, whose values are positions.
        """
        figure, arrays = _dependence_figure(num_variables)

        (heat_map,) = figure.data

        self.assertNotIn(heat_map.hoverinfo, ("skip", "none"))
        hover = heat_map.hovertemplate
        self.assertIn(_ROW_LABEL_DIRECTIVE, hover)
        self.assertIn(_COLUMN_LABEL_DIRECTIVE, hover)
        self.assertRegex(hover, r"%\{z[:}]")
        self.assertNotRegex(hover, r"%\{[xy][:}]")
        labels = arrays["labels"]
        for row in range(num_variables):
            for column in range(num_variables):
                self.assertSequenceEqual(
                    _hover_labels(heat_map, row, column),
                    [labels[row], labels[column]],
                    msg=f"row {row}, column {column}",
                )

    @parameterized.named_parameters(*_FAMILIES)
    def test_title_names_the_view_and_the_family_and_no_scale(self, family):
        """The title holds Kendall's tau and the family's phrase, and no scale's."""
        figure, _ = _dependence_figure(3, family)

        title = figure.layout.title.text

        self.assertIn(_DEPENDENCE_PHRASE, title)
        for member, phrase in _FAMILY_PHRASES.items():
            self.assertEqual(phrase in title, member is family, msg=title)
        for phrase in _SCALE_PHRASES.values():
            self.assertNotIn(phrase, title)

    @parameterized.named_parameters(*_FAMILIES)
    def test_only_the_empirical_beta_title_says_the_values_are_of_the_ranks(
        self, family
    ):
        """Empirical beta values are the data's rank correlation, and say so."""
        figure, _ = _dependence_figure(3, family)

        title = figure.layout.title.text

        said = _RANKS_PHRASE in title
        self.assertEqual(said, family is CopulaFamily.EMPIRICAL_BETA, msg=title)

    @parameterized.named_parameters(*_WRITTEN_SIZES, *_UNWRITTEN_SIZES)
    def test_equal_inputs_give_equal_figures(self, num_variables):
        """Two calls with an equal matrix give two figures with one ``to_dict()``."""
        first, _ = _dependence_figure(num_variables)
        second, _ = _dependence_figure(num_variables)

        self.assertIsNot(first, second)
        np.testing.assert_equal(second.to_dict(), first.to_dict())
        for trace in first.data:
            self.assertIsNone(trace.uid, msg="a generated ID differs by call")


class ScenarioCurvesTest(parameterized.TestCase):
    """``scenario_curves`` draws a panel of curves and marks per variable."""

    @parameterized.named_parameters(*_VIEWS_AND_CURVE_GRID_SIZES)
    def test_panels_fill_rows_of_the_documented_width(self, view, num_variables):
        """Variable i's panel is in row i // 4 and column i % 4, and no other is."""
        figure, arrays, _ = _scenario_figure(view, num_variables, 3)
        across = _PlotScenarios.SCENARIO_COLUMNS.value

        panels = _panels(figure)

        expected = [divmod(variable, across) for variable in range(num_variables)]
        self.assertCountEqual(panels, expected)
        for variable, panel in enumerate(expected):
            marginal = panels[panel][0]
            np.testing.assert_array_equal(marginal.x, arrays["marginal_x"][variable])
        layout = figure.to_dict()["layout"]
        drawn = [key for key in layout if key.startswith("xaxis")]
        self.assertLen(drawn, num_variables, msg="an empty panel is drawn")

    @parameterized.named_parameters(*_CURVE_GRID_SIZES)
    def test_every_panel_axis_has_its_variables_label(self, num_variables):
        """Each panel's horizontal axis is titled with its variable's label."""
        figure, arrays, _ = _scenario_figure(CopulaPlotOptions.PDF, num_variables, 3)

        panels = _curve_panels(figure, num_variables)

        for traces, label in zip(panels, arrays["labels"], strict=True):
            axis = _layout_axis(figure, _axis_id(traces[0], "x"))
            self.assertEqual(axis.title.text, label)

    @parameterized.named_parameters(*_VIEWS_FAMILIES_AND_BATCH_SIZES)
    def test_title_names_the_view_the_family_and_the_variables_own_scales(
        self, view, family, num_scenarios
    ):
        """The title holds the fixed phrase of each, and of no other."""
        figure, _, _ = _scenario_figure(
            view, _CURVE_VARIABLES, num_scenarios, family=family
        )

        title = figure.layout.title.text

        for member, phrase in _VIEW_PHRASES.items():
            self.assertEqual(phrase in title, member is view, msg=title)
        for member, phrase in _FAMILY_PHRASES.items():
            self.assertEqual(phrase in title, member is family, msg=title)
        self.assertIn(_SCALE_PHRASES[CopulaPlotScale.DATA], title)
        self.assertNotIn(_SCALE_PHRASES[CopulaPlotScale.COPULA], title)

    @parameterized.named_parameters(*_VIEWS_AND_BATCH_SIZES)
    def test_panel_starts_with_the_marginal_curve_drawn_once(self, view, num_scenarios):
        """A panel's first trace is the variable's own curve, and no other is."""
        figure, arrays, _ = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)

        panels = _curve_panels(figure, _CURVE_VARIABLES)

        for variable, traces in enumerate(panels):
            named = [trace for trace in traces if trace.name == _MARGINAL_NAME]
            self.assertLen(named, 1)
            marginal = traces[0]
            self.assertIs(marginal, named[0])
            self.assertIsInstance(marginal, (go.Scatter, go.Scattergl))
            self.assertEqual(marginal.mode, "lines")
            np.testing.assert_array_equal(marginal.x, arrays["marginal_x"][variable])
            np.testing.assert_array_equal(marginal.y, arrays["marginal_y"][variable])

    @parameterized.named_parameters(*_VIEWS_AND_BATCH_SIZES)
    def test_scenario_has_a_conditional_curve_unless_the_variable_is_fixed(
        self, view, num_scenarios
    ):
        """A free or interval variable gets the scenario's curve, a fixed one none."""
        figure, arrays, names = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)

        panels = _curve_panels(figure, _CURVE_VARIABLES)

        for variable, traces in enumerate(panels):
            for scenario, name in enumerate(names):
                curves, _ = _scenario_traces(traces, name)
                where = f"variable {variable}, scenario {scenario}"
                if arrays["modes"][scenario, variable] == ConditionMode.EQUAL.value:
                    self.assertEmpty(curves, msg=where)
                    continue
                self.assertLen(curves, 1, msg=where)
                (curve,) = curves
                self.assertIsInstance(curve, (go.Scatter, go.Scattergl))
                self.assertEqual(curve.mode, "lines")
                np.testing.assert_array_equal(
                    curve.x, arrays["conditional_x"][scenario, variable]
                )
                np.testing.assert_array_equal(
                    curve.y, arrays["conditional_y"][scenario, variable]
                )

    @parameterized.named_parameters(*_VIEWS_AND_BATCH_SIZES)
    def test_marks_are_vertical_lines_at_the_stored_values(self, view, num_scenarios):
        """A fixed value and each finite interval end is a line trace at it."""
        figure, arrays, names = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)

        panels = _curve_panels(figure, _CURVE_VARIABLES)

        for variable, traces in enumerate(panels):
            for scenario, name in enumerate(names):
                curves, marks = _scenario_traces(traces, name)
                where = f"variable {variable}, scenario {scenario}"
                drawn_at = sorted(float(mark.x[0]) for mark in marks)
                self.assertEqual(
                    drawn_at, _stored_marks(arrays, scenario, variable), msg=where
                )
                lowest, highest = _extent([traces[0], *curves], "y")
                for mark in marks:
                    self.assertIsInstance(mark, go.Scatter)
                    self.assertEqual(mark.mode, "lines")
                    bottom, top = _extent([mark], "y")
                    self.assertLessEqual(bottom, lowest, msg=where)
                    self.assertGreaterEqual(top, highest, msg=where)

    def test_only_a_fixed_value_and_finite_interval_ends_are_marked(self):
        """Infinite ends and the entries a mode ignores give no mark."""
        arrays = _scenario_arrays(_CURVE_VARIABLES, 1)
        arrays["modes"] = np.array(
            [
                [
                    ConditionMode.EQUAL.value,
                    ConditionMode.INTERVAL.value,
                    ConditionMode.INTERVAL.value,
                    ConditionMode.INTERVAL.value,
                    ConditionMode.FREE.value,
                ]
            ]
        )
        arrays["lower"] = np.array([[1.5, -np.inf, 17.0, -np.inf, 38.0]])
        arrays["upper"] = np.array([[2.5, 12.0, np.inf, np.inf, 42.0]])
        # Per variable: the fixed value and not the unused upper entry; the
        # one finite end of each half-open interval; nothing for an interval
        # with no finite end; nothing for a free variable, whatever is stored.
        expected = [[1.5], [12.0], [17.0], [], []]

        figure = _figures().scenario_curves(
            view=CopulaPlotOptions.CDF, **arrays, family=CopulaFamily.STUDENT_T
        )

        panels = _curve_panels(figure, _CURVE_VARIABLES)
        for traces, values in zip(panels, expected, strict=True):
            _, marks = _scenario_traces(traces, _CONDITIONAL_NAME)
            self.assertEqual([float(mark.x[0]) for mark in marks], values)

    @parameterized.named_parameters(*_EXACT_VIEWS)
    def test_scenario_is_drawn_in_a_batch_as_it_is_drawn_alone(self, view):
        """A scenario's curves and marks hold the same numbers either way."""
        batch, arrays, names = _scenario_figure(view, _CURVE_VARIABLES, 3)
        batch_panels = _curve_panels(batch, _CURVE_VARIABLES)

        for scenario, name in enumerate(names):
            alone = _figures().scenario_curves(
                view=view,
                **_one_scenario(arrays, scenario),
                family=CopulaFamily.EMPIRICAL_BETA,
            )
            alone_panels = _curve_panels(alone, _CURVE_VARIABLES)
            for in_batch, by_itself in zip(batch_panels, alone_panels, strict=True):
                curves, marks = _scenario_traces(in_batch, name)
                expected = _scenario_traces(by_itself, _CONDITIONAL_NAME)
                expected_curves, expected_marks = expected
                self.assertLen(curves, len(expected_curves))
                self.assertLen(marks, len(expected_marks))
                pairs = zip(
                    curves + marks, expected_curves + expected_marks, strict=True
                )
                for drawn, reference in pairs:
                    np.testing.assert_array_equal(drawn.x, reference.x)
                    np.testing.assert_array_equal(drawn.y, reference.y)

    @parameterized.named_parameters(*_VIEWS_AND_BATCH_SIZES)
    def test_every_line_has_the_color_and_dash_of_its_position(
        self, view, num_scenarios
    ):
        """The marginal is solid gray; a scenario's curves and marks its own."""
        figure, _, names = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)
        styles = {_MARGINAL_NAME: _MARGINAL_LINE}
        styles.update(zip(names, _SCENARIO_LINES, strict=False))

        seen = set()
        for trace in figure.data:
            self.assertEqual(_line(trace), styles[trace.name], msg=trace.name)
            seen.add((trace.name, _is_mark(trace)))

        for name in names:
            self.assertIn((name, False), seen, msg="no curve was checked")
            self.assertIn((name, True), seen, msg="no mark was checked")

    def test_one_scenarios_curve_and_the_marginals_differ_in_dash_and_legend(self):
        """A lone scenario's curve is told from the marginal's without color."""
        figure, _, _ = _scenario_figure(CopulaPlotOptions.PDF, _CURVE_VARIABLES)

        marginal, conditional = _curve_panels(figure, _CURVE_VARIABLES)[0]

        self.assertFalse(_is_mark(conditional), msg="variable 0 is free")
        self.assertEqual(_legend_names(figure), [_MARGINAL_NAME, _CONDITIONAL_NAME])
        self.assertNotEqual(marginal.line.dash, conditional.line.dash)
        self.assertNotEqual(marginal.line.color, conditional.line.color)

    @parameterized.named_parameters(*_EXACT_VIEWS)
    def test_nine_lines_of_a_full_batch_differ_in_color_and_in_dash(self, view):
        """Eight scenarios and the marginal: no two share a color or a dash."""
        num_scenarios = _PlotScenarios.MAX_SCENARIOS.value
        figure, _, names = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)

        lines = {trace.name: _line(trace) for trace in figure.data}

        self.assertCountEqual(lines, [_MARGINAL_NAME, *names])
        self.assertLen({color for color, _ in lines.values()}, num_scenarios + 1)
        self.assertLen({dash for _, dash in lines.values()}, num_scenarios + 1)

    @parameterized.named_parameters(*_VIEWS_AND_BATCH_SIZES)
    def test_legend_names_the_marginal_and_then_each_scenario_once(
        self, view, num_scenarios
    ):
        """One entry per line to tell apart, which shows and hides its traces."""
        figure, _, names = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)

        self.assertEqual(_legend_names(figure), [_MARGINAL_NAME, *names])
        groups = {}
        for trace in figure.data:
            self.assertIsNotNone(trace.legendgroup, msg=trace.name)
            groups.setdefault(trace.name, set()).add(trace.legendgroup)
        for name, of_name in groups.items():
            self.assertLen(of_name, 1, msg=f"{name} is shown and hidden in parts")
        distinct = {group for of_name in groups.values() for group in of_name}
        self.assertLen(distinct, len(names) + 1)

    def test_scenario_fixed_on_every_variable_keeps_its_legend_entry(self):
        """A scenario with marks and no curve is still named in the legend."""
        arrays = _scenario_arrays(2, 2)
        arrays["modes"] = np.array(
            [
                [ConditionMode.EQUAL.value, ConditionMode.EQUAL.value],
                [ConditionMode.FREE.value, ConditionMode.FREE.value],
            ]
        )
        names = list(_SCENARIO_NAMES[:2])

        figure = _figures().scenario_curves(
            view=CopulaPlotOptions.SF,
            **arrays,
            family=CopulaFamily.EMPIRICAL_BETA,
            scenario_labels=names,
        )

        self.assertEqual(_legend_names(figure), [_MARGINAL_NAME, *names])
        for variable, traces in enumerate(_curve_panels(figure, 2)):
            marginal, mark, curve = traces
            self.assertEqual(marginal.name, _MARGINAL_NAME)
            self.assertEqual((mark.name, _is_mark(mark)), (names[0], True))
            self.assertEqual(float(mark.x[0]), arrays["lower"][0, variable])
            self.assertEqual((curve.name, _is_mark(curve)), (names[1], False))
            self.assertEqual(_line(mark), _SCENARIO_LINES[0])

    @parameterized.named_parameters(*_VIEWS_AND_BATCH_SIZES)
    def test_curve_hover_gives_the_label_both_numbers_and_the_curve_name(
        self, view, num_scenarios
    ):
        """A curve's hover names its variable, the plotted number and itself."""
        figure, arrays, _ = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)
        number = _VIEW_PHRASES[view].lower()

        panels = _curve_panels(figure, _CURVE_VARIABLES)

        for traces, label in zip(panels, arrays["labels"], strict=True):
            for curve in traces:
                if _is_mark(curve):
                    continue
                hover = curve.hovertemplate
                self.assertIn(label, hover)
                self.assertRegex(hover, r"%\{x[:}]")
                self.assertRegex(hover, r"%\{y[:}]")
                self.assertIn(number, hover.lower())
                self.assertTrue(curve.name)
                self.assertIn(curve.name, hover)

    @parameterized.named_parameters(*_VIEWS_AND_BATCH_SIZES)
    def test_mark_hover_gives_the_label_the_value_and_the_scenario(
        self, view, num_scenarios
    ):
        """A mark's hover names its variable, its position and its scenario."""
        figure, arrays, names = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)

        panels = _curve_panels(figure, _CURVE_VARIABLES)

        checked = 0
        for traces, label in zip(panels, arrays["labels"], strict=True):
            for mark in filter(_is_mark, traces):
                hover = mark.hovertemplate
                self.assertIn(label, hover)
                self.assertRegex(hover, r"%\{x[:}]")
                self.assertIn(mark.name, names)
                self.assertIn(mark.name, hover)
                checked += 1
        self.assertGreater(checked, 0, msg="no mark was checked")

    @parameterized.named_parameters(*_VIEWS_AND_BATCH_SIZES)
    def test_panel_range_takes_in_every_curve_and_mark(self, view, num_scenarios):
        """Every trace is drawn, and no axis has a range that cuts one off."""
        figure, _, _ = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)

        panels = _curve_panels(figure, _CURVE_VARIABLES)

        for traces in panels:
            for trace in traces:
                self.assertNotIn(trace.visible, _NOT_DRAWN, msg=trace.name)
            for letter in ("x", "y"):
                axis_id = _axis_id(traces[0], letter)
                source = _range_source(figure, axis_id)
                if isinstance(source, str):
                    # Plotly chooses the range, from every trace on the axis.
                    autorange = _layout_axis(figure, source).autorange
                    self.assertIn(autorange, (None, True), msg=axis_id)
                    continue
                lowest, highest = _extent(traces, letter)
                self.assertLessEqual(min(source), lowest, msg=axis_id)
                self.assertGreaterEqual(max(source), highest, msg=axis_id)

    def test_figure_has_no_color_bar(self):
        """Nothing in a figure of curves is color-mapped, so it has no color bar."""
        figure, _, _ = _scenario_figure(CopulaPlotOptions.PDF, _CURVE_VARIABLES, 3)

        self.assertNotIn("coloraxis", figure.to_dict()["layout"])
        for trace in figure.data:
            self.assertIsNone(trace.marker.showscale)
            self.assertIsNone(trace.marker.coloraxis)

    @parameterized.named_parameters(*_VIEWS_AND_BATCH_SIZES)
    def test_equal_inputs_give_equal_figures(self, view, num_scenarios):
        """Two calls with equal arrays give two figures with one ``to_dict()``."""
        first, _, _ = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)
        second, _, _ = _scenario_figure(view, _CURVE_VARIABLES, num_scenarios)

        self.assertIsNot(first, second)
        np.testing.assert_equal(second.to_dict(), first.to_dict())
        for trace in first.data:
            self.assertIsNone(trace.uid, msg="a generated ID differs by call")


class FixedVariablesTitleTest(parameterized.TestCase):
    """``samples_pair_grid`` states a scenario's fixed variables in its title."""

    @parameterized.named_parameters(
        ("whole_number", 14.0, "14"),
        ("negative_whole_number", -3.0, "-3"),
        ("one_decimal", 2.5, "2.5"),
        ("six_digits_kept", 1234.56, "1234.56"),
        ("rounded_to_six_digits", 0.123456789, "0.123457"),
        ("rounded_before_the_point", 123456.7, "123457"),
    )
    def test_title_writes_a_fixed_value_to_six_significant_digits(self, value, text):
        """The value follows its label and an equals sign, with no spare zero."""
        arrays = _arrays(2, _NUM_SAMPLES)

        figure = _figures().samples_pair_grid(
            **arrays,
            family=CopulaFamily.STUDENT_T,
            scale=CopulaPlotScale.DATA,
            fixed=[("column 0 (ID 101)", value)],
        )

        # The value ends where its digits end: no further digit, point or
        # exponent follows it.
        statement = re.escape(f"column 0 (ID 101) = {text}") + r"(?![\d.e])"
        self.assertRegex(figure.layout.title.text, statement)

    @parameterized.named_parameters(*_FAMILIES)
    def test_title_lists_the_fixed_variables_in_the_order_given(self, family):
        """Each fixed variable is stated, after the view's own phrases."""
        arrays = _arrays(3, _NUM_SAMPLES)
        fixed = [("column 0 (ID 101)", 14.0), ("stock", -0.5), ("volume", 3.25)]

        figure = _figures().samples_pair_grid(
            **arrays, family=family, scale=CopulaPlotScale.DATA, fixed=fixed
        )

        title = figure.layout.title.text
        statements = ["column 0 (ID 101) = 14", "stock = -0.5", "volume = 3.25"]
        places = [title.find(statement) for statement in statements]
        self.assertNotIn(-1, places, msg=title)
        self.assertEqual(places, sorted(places), msg=title)
        self.assertIn(_SAMPLES_PHRASE, title)
        self.assertIn(_FAMILY_PHRASES[family], title)
        self.assertIn(_SCALE_PHRASES[CopulaPlotScale.DATA], title)

    def test_fixed_variables_change_the_title_and_nothing_else(self):
        """The grid shows the variables given, fixed ones or not."""
        arrays = _arrays(3, _NUM_SAMPLES)
        settings = {"family": CopulaFamily.STUDENT_T, "scale": CopulaPlotScale.DATA}
        plain = _figures().samples_pair_grid(**arrays, **settings)

        figure = _figures().samples_pair_grid(
            **arrays, **settings, fixed=[("stock", 14.0)]
        )

        self.assertNotEqual(figure.layout.title.text, plain.layout.title.text)
        figure.update_layout(title_text=plain.layout.title.text)
        np.testing.assert_equal(figure.to_dict(), plain.to_dict())

    def test_no_fixed_variable_leaves_the_title_as_it_was(self):
        """An empty list of fixed variables gives the figure of a joint model."""
        arrays = _arrays(3, _NUM_SAMPLES)
        settings = {"family": CopulaFamily.STUDENT_T, "scale": CopulaPlotScale.DATA}
        plain = _figures().samples_pair_grid(**arrays, **settings)

        figure = _figures().samples_pair_grid(**arrays, **settings, fixed=[])

        np.testing.assert_equal(figure.to_dict(), plain.to_dict())

    def test_one_variable_that_is_not_fixed_gives_its_panel_alone(self):
        """One variable is one panel: its histogram under its curve."""
        arrays = _arrays(1, _NUM_SAMPLES)

        figure = _figures().samples_pair_grid(
            **arrays,
            family=CopulaFamily.EMPIRICAL_BETA,
            scale=CopulaPlotScale.DATA,
            fixed=[("weeks", 14.0)],
        )

        panels = _panels(figure)
        self.assertCountEqual(panels, [(0, 0)])
        histogram, curve = panels[0, 0]
        self.assertIsInstance(histogram, go.Histogram)
        np.testing.assert_array_equal(histogram.x, arrays["samples"][:, 0])
        np.testing.assert_array_equal(curve.x, arrays["curve_x"][0])
        np.testing.assert_array_equal(curve.y, arrays["curve_density"][0])
        self.assertIn("weeks = 14", figure.layout.title.text)


class SamplesDataOverlayTest(parameterized.TestCase):
    """``samples_pair_grid`` overlays the user's data on a model's samples."""

    @parameterized.named_parameters(*_GRID_SIZES_AND_ROW_COUNTS)
    def test_pair_panel_holds_the_samples_and_then_every_data_row(
        self, num_variables, num_rows
    ):
        """Panel (r, c) plots every sample, then every data row, as given."""
        figure, arrays, data = _overlay_figure(num_variables, num_rows)

        panels = _panels(figure)

        for row, column in _pair_positions(num_variables):
            samples, observed = panels[row, column]
            for scatter in (samples, observed):
                self.assertIs(type(scatter), go.Scatter)
                self.assertEqual(scatter.mode, "markers")
            np.testing.assert_array_equal(samples.x, arrays["samples"][:, column])
            np.testing.assert_array_equal(samples.y, arrays["samples"][:, row])
            np.testing.assert_array_equal(observed.x, data[:, column])
            np.testing.assert_array_equal(observed.y, data[:, row])

    @parameterized.named_parameters(*_GRID_SIZES_AND_ROW_COUNTS)
    def test_diagonal_panel_is_the_datas_histogram_under_the_curve(
        self, num_variables, num_rows
    ):
        """The data's histogram takes the samples' place; the curve stays."""
        figure, arrays, data = _overlay_figure(num_variables, num_rows)

        panels = _panels(figure)

        for variable in range(num_variables):
            histogram, curve = panels[variable, variable]
            self.assertIsInstance(histogram, go.Histogram)
            self.assertEqual(histogram.histnorm, "probability density")
            np.testing.assert_array_equal(histogram.x, data[:, variable])
            self.assertIsNone(histogram.y)
            self.assertIsInstance(curve, (go.Scatter, go.Scattergl))
            self.assertEqual(curve.mode, "lines")
            np.testing.assert_array_equal(curve.x, arrays["curve_x"][variable])
            np.testing.assert_array_equal(curve.y, arrays["curve_density"][variable])

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_series_differ_by_marker_symbol_and_by_color(self, num_variables):
        """Each series has one marker throughout, and the two share neither part."""
        figure, _, _ = _overlay_figure(num_variables, 7)

        panels = _panels(figure)

        pairs = [panels[position] for position in _pair_positions(num_variables)]
        sample_markers = {_marker(samples) for samples, _ in pairs}
        data_markers = {_marker(observed) for _, observed in pairs}
        self.assertLen(sample_markers, 1, msg=sample_markers)
        self.assertLen(data_markers, 1, msg=data_markers)
        ((sample_symbol, sample_color),) = sample_markers
        ((data_symbol, data_color),) = data_markers
        for part in (sample_symbol, sample_color, data_symbol, data_color):
            self.assertTrue(part, msg="every marker sets its symbol and its color")
        self.assertNotEqual(data_symbol, sample_symbol)
        self.assertNotEqual(data_color, sample_color)

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_legend_names_the_curve_the_samples_and_the_data_once_each(
        self, num_variables
    ):
        """One legend entry per series and curve, however many panels show it."""
        figure, _, _ = _overlay_figure(num_variables, 7)

        panels = _panels(figure)

        self.assertCountEqual(
            _legend_names(figure), [_DENSITY_NAME, _MODEL_NAME, _DATA_NAME]
        )
        pairs = [panels[position] for position in _pair_positions(num_variables)]
        self.assertEqual({samples.name for samples, _ in pairs}, {_MODEL_NAME})
        self.assertEqual({observed.name for _, observed in pairs}, {_DATA_NAME})
        sample_groups = {samples.legendgroup for samples, _ in pairs}
        data_groups = {observed.legendgroup for _, observed in pairs}
        self.assertLen(sample_groups, 1, msg=sample_groups)
        self.assertLen(data_groups, 1, msg=data_groups)
        self.assertNotEqual(data_groups, sample_groups)
        self.assertNotIn(None, data_groups | sample_groups)

    def test_diagonal_histogram_is_shown_and_hidden_with_the_data(self):
        """A histogram has the data's color and legend group and no entry."""
        figure, _, _ = _overlay_figure(3, 7)

        panels = _panels(figure)

        _, observed = panels[1, 0]
        for variable in range(3):
            histogram, _ = panels[variable, variable]
            self.assertIs(histogram.showlegend, False)
            self.assertEqual(histogram.legendgroup, observed.legendgroup)
            self.assertEqual(histogram.marker.color, observed.marker.color)

    def test_data_hover_gives_both_labels_both_values_and_the_series(self):
        """A data point's hover names its two variables, their values and "data"."""
        figure, arrays, _ = _overlay_figure(3, 7)
        labels = arrays["labels"]

        panels = _panels(figure)

        for row, column in _pair_positions(3):
            _, observed = panels[row, column]
            hover = observed.hovertemplate
            self.assertIn(labels[column], hover)
            self.assertIn(labels[row], hover)
            self.assertRegex(hover, r"%\{x[:}]")
            self.assertRegex(hover, r"%\{y[:}]")
            self.assertIn(_DATA_NAME, hover)

    @parameterized.named_parameters(
        # (k, data rows, samples beyond the limit's share, trace type). The
        # samples are the limit's share per pair panel less the data rows,
        # plus 0 or 1: 15,000 + 5,000 = 20,000 and 15,001 + 5,000 = 20,001
        # points in one pair; 20,000 samples alone are at the limit, and one
        # data row takes them over it; three pairs hold 3 * (6,000 + 666) =
        # 19,998 and 3 * (6,001 + 666) = 20,001.
        ("one_pair_at_the_limit", 2, 5_000, 0, go.Scatter),
        ("one_pair_one_sample_above", 2, 5_000, 1, go.Scattergl),
        ("one_pair_one_data_row_above", 2, 1, 1, go.Scattergl),
        ("three_pairs_within", 3, 666, 0, go.Scatter),
        ("three_pairs_one_sample_above", 3, 666, 1, go.Scattergl),
    )
    def test_scatters_switch_to_webgl_counting_the_data_rows(
        self, num_variables, num_rows, extra_samples, trace_type
    ):
        """The data's points count toward the limit, and no figure mixes types."""
        num_pairs = num_variables * (num_variables - 1) // 2
        limit = _PlotPairGrid.WEBGL_POINTS.value
        num_samples = limit // num_pairs - num_rows + extra_samples
        num_points = (num_samples + num_rows) * num_pairs
        self.assertEqual(num_points > limit, trace_type is go.Scattergl)
        figure, arrays, data = _overlay_figure(num_variables, num_rows, num_samples)

        panels = _panels(figure)

        for trace in figure.data:
            if not isinstance(trace, go.Histogram):
                self.assertIs(type(trace), trace_type)
        for row, column in _pair_positions(num_variables):
            samples, observed = panels[row, column]
            np.testing.assert_array_equal(samples.x, arrays["samples"][:, column])
            np.testing.assert_array_equal(observed.y, data[:, row])

    def test_data_outside_the_samples_is_drawn_where_it_lies(self):
        """No axis range of a variable cuts off its data or its samples."""
        figure, arrays, data = _overlay_figure(3, 7, offset=_DATA_FAR_AWAY)

        panels = _panels(figure)

        for variable in range(3):
            sources = {
                _range_source(figure, axis_id)
                for axis_id in _variable_axes(panels, variable)
            }
            self.assertLen(sources, 1, msg=f"variable {variable}: {sources}")
            (source,) = sources
            if isinstance(source, tuple):
                low, high = source
                shown = np.concatenate(
                    [arrays["samples"][:, variable], data[:, variable]]
                )
                self.assertLessEqual(low, shown.min())
                self.assertGreaterEqual(high, shown.max())
        _, observed = panels[2, 1]
        np.testing.assert_array_equal(observed.x, data[:, 1])
        np.testing.assert_array_equal(observed.y, data[:, 2])

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_no_data_gives_the_figure_drawn_without_it(self, num_variables):
        """``data=None`` is the default: the figure holds the samples alone."""
        arrays = _arrays(num_variables, _NUM_SAMPLES)
        settings = {"family": CopulaFamily.STUDENT_T, "scale": CopulaPlotScale.COPULA}
        plain = _figures().samples_pair_grid(**arrays, **settings)

        figure = _figures().samples_pair_grid(**arrays, **settings, data=None)

        np.testing.assert_equal(figure.to_dict(), plain.to_dict())
        panels = _panels(figure)
        for row, column in _pair_positions(num_variables):
            (samples,) = panels[row, column]
            self.assertEqual(samples.name, _MODEL_NAME)
        for variable in range(num_variables):
            histogram, _ = panels[variable, variable]
            np.testing.assert_array_equal(histogram.x, arrays["samples"][:, variable])
        self.assertCountEqual(_legend_names(figure), [_DENSITY_NAME, _MODEL_NAME])

    def test_figure_has_no_color_bar(self):
        """The data adds nothing color-mapped, so no color bar is drawn."""
        figure, _, _ = _overlay_figure(3, 7)

        self.assertNotIn("coloraxis", figure.to_dict()["layout"])
        for trace in figure.data:
            self.assertIsNone(trace.marker.showscale)
            self.assertIsNone(trace.marker.coloraxis)

    @parameterized.named_parameters(
        ("svg_scatters", _NUM_SAMPLES),
        ("webgl_scatters", _PlotPairGrid.WEBGL_POINTS.value),
    )
    def test_equal_inputs_give_equal_figures(self, num_samples):
        """Two calls with equal arrays and data give one ``to_dict()``."""
        first, _, _ = _overlay_figure(3, 7, num_samples)
        second, _, _ = _overlay_figure(3, 7, num_samples)

        self.assertIsNot(first, second)
        np.testing.assert_equal(second.to_dict(), first.to_dict())
        for trace in first.data:
            self.assertIsNone(trace.uid, msg="a generated ID differs by call")


class PairGridVerticalAxisTest(parameterized.TestCase):
    """A pair grid's vertical axes: diagonals from 0, titles against the ticks."""

    def _assert_every_diagonal_axis_reaches_zero(
        self, figure: go.Figure, num_variables: int
    ) -> None:
        """Check each diagonal's vertical axis is autoranged and includes 0.

        Args:
            figure: A pair grid.
            num_variables: The number of variables k.
        """
        panels = _panels(figure)
        for variable in range(num_variables):
            traces = panels[variable, variable]
            axis = _layout_axis(figure, _axis_id(traces[-1], "y"))
            self.assertIsNone(axis.range, msg=f"variable {variable}")
            self.assertIn(axis.autorange, (None, True), msg=f"variable {variable}")
            self.assertEqual(axis.rangemode, "tozero", msg=f"variable {variable}")

    @parameterized.named_parameters(*_GRID_SIZES)
    def test_samples_diagonal_axis_reaches_zero(self, num_variables):
        """A density of 1 give or take rounding draws flat, not as noise."""
        arrays = _arrays(num_variables, _NUM_SAMPLES)
        # A uniform margin's density as computed: 1 give or take 1e-12, the
        # size of the rounding seen on the copula scale.
        noise = 1e-12 * (-1.0) ** np.arange(_CURVE_POINTS)
        arrays["curve_density"] = np.ones((num_variables, _CURVE_POINTS)) + noise
        figure = _figures().samples_pair_grid(
            **arrays, family=CopulaFamily.EMPIRICAL_BETA, scale=CopulaPlotScale.COPULA
        )

        self._assert_every_diagonal_axis_reaches_zero(figure, num_variables)

    @parameterized.named_parameters(*_EXACT_VIEWS_AND_SIZES)
    def test_exact_diagonal_axis_reaches_zero(self, view, num_variables):
        """Each exact view's diagonal curve is drawn from 0, flat or not."""
        arrays = _exact_arrays(view, num_variables)
        # A uniform margin's density as computed: 1 give or take 1e-12.
        noise = 1e-12 * (-1.0) ** np.arange(_CURVE_POINTS)
        arrays["curve_y"] = np.ones((num_variables, _CURVE_POINTS)) + noise
        figure = _figures().exact_pair_grid(
            view=view,
            **arrays,
            family=CopulaFamily.EMPIRICAL_BETA,
            scale=CopulaPlotScale.COPULA,
        )

        self._assert_every_diagonal_axis_reaches_zero(figure, num_variables)

    @parameterized.named_parameters(*_EXACT_VIEWS_AND_SIZES)
    def test_vertical_axis_title_sits_against_its_ticks(self, view, num_variables):
        """An inner panel's vertical title stays out of the panel to its left."""
        figure, _ = _exact_figure(view, num_variables)

        panels = _panels(figure)

        for panel, traces in panels.items():
            axis = _layout_axis(figure, _axis_id(traces[0], "y"))
            self.assertEqual(axis.title.standoff, 0, msg=f"panel {panel}")


if __name__ == "__main__":
    absltest.main()
