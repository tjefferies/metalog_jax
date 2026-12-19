# Copyright: Travis Jefferies 2026
"""Plotly figures of a copula's plots, assembled from NumPy arrays.

This module only draws. It takes arrays that are already computed, the
variables' labels and the enum members a title names, and returns a
``plotly.graph_objects.Figure``. It reads no model, computes no probability
and uses no JAX, and it never displays a figure: the caller does.

A pair grid shows k variables in k rows and k columns of panels. Panel
(i, i), on the diagonal, is variable i's own panel. Panel (r, c) below the
diagonal, with c before r, has variable c on its horizontal axis and variable
r on its vertical axis. No panel is drawn above the diagonal. Every axis that
shows a variable follows the horizontal axis of that variable's diagonal
panel, so a variable has one range in the whole figure, and zooming one panel
moves the others with it. A diagonal panel's vertical axis shows the number its
curve plots, follows nothing and reaches down to 0, so a curve that is flat up
to rounding draws flat.

The density, cumulative and survival views color their pair panels on one
color axis with one color bar, so equal colors mean equal numbers in every
panel of a figure. The dependence view is one matrix, not a pair grid. Its
rows and columns sit on the variables' positions, 0 to k - 1, and the labels
are the axes' tick text, so two variables with one label keep a row and a
column each.

A scenario's density, cumulative and survival views are a wrapped grid of
panels, one per variable, with the marginal's curve and each scenario's
curves and marks as lines. Each scenario has its own color, dash style and
legend group, set by its position in the batch, so scenarios with one name
keep a legend entry each.

Equal inputs give figures with an equal ``to_dict()``: the traces are added in
a fixed order (the panels row by row from the top, each row from the left, so
by variable, and within a panel by series) and no trace has a generated ID.

The layout (the grid, the matched axes, the axis labels, the title and the
legend) is kept apart from the traces of any one view, so that a further view
on the same grid adds its own traces and reuses the layout.

A pair grid writes a label into hover text as it is given, so a label that
holds a Plotly hover directive such as ``%{x}`` is filled in by Plotly. The
dependence view keeps its labels in the trace's ``customdata``, which Plotly
shows as they are.

Classes:
    _MarkerStyle: The name and marker of a series of points (private).
    _LineStyle: The name and line of a curve (private).
    _SurfaceStyle: How a view draws a pair panel and a curve (private).
    _ScenarioLineStyles: The lines of a scenario's curve figure (private).
    _Series: A series of lines in a scenario's curve figure (private).
    _CurvePanel: What a variable's panel of a scenario figure shares (private).

Functions:
    samples_pair_grid: The samples view: scatters, histograms and curves.
    exact_pair_grid: The density, cumulative or survival view.
    dependence_matrix: The dependence view: Kendall's tau of every pair.
    scenario_curves: A scenario's density, cumulative or survival view.
    _title: The title of a view of a family on a scale (private).
    _dependence_title: The title of a family's dependence view (private).
    _fixed_statement: A title's statement of fixed variables (private).
    _panels: The panels of a pair grid, in drawing order (private).
    _horizontal_axis_id: The ID of a panel's horizontal axis (private).
    _pair_grid: An empty pair grid with matched, labelled axes (private).
    _diagonal_axes: Title the diagonal panels' vertical axes, from 0 (private).
    _scatter_type: The scatter trace type for a number of points (private).
    _points: The scatter of one series in a pair panel (private).
    _histogram: The histogram of one series in a diagonal panel (private).
    _curve: A curve in a variable's panel (private).
    _surface: The cells or contours of one pair panel (private).
    _name_each_series_once: Give each legend group one entry (private).
    _scenario_panel: Where a variable's panel is in a scenario figure (private).
    _scenario_grid: The empty wrapped grid of a scenario figure (private).
    _scenario_series: Each scenario's legend group and line (private).
    _series_line: One line of a series in a scenario figure (private).
    _curve_hover: A curve's hover template in a scenario figure (private).
    _marked_values: Where a scenario marks a variable's panel (private).
    _scenario_lines: A scenario's curve and marks in a panel (private).
    _label_axis: A matrix axis that shows labels at positions (private).
    _cell_labels: The row and column labels of a matrix's cells (private).

See Also:
    metalog_jax.copula.plot: Validates a plot's arguments and shows the figure.
    metalog_jax.copula.enums: ``_PlotPairGrid`` and ``_PlotScenarios``, the limits used here.
    plotly.subplots.make_subplots: The grid of panels.
"""

from collections.abc import Sequence
from typing import Final, NamedTuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
    _PlotPairGrid,
    _PlotScenarios,
)


class _MarkerStyle(NamedTuple):
    """The name and marker of a series of points.

    Series that must be told apart differ by symbol as well as by color.

    Attributes:
        name: The series' name, in the legend and in hover text.
        color: The marker's color, as a hexadecimal string.
        symbol: Plotly's name of the marker's symbol.
    """

    name: str
    color: str
    symbol: str


class _LineStyle(NamedTuple):
    """The name and line of a curve.

    Curves that must be told apart differ by dash style as well as by color.

    Attributes:
        name: The curve's name, in the legend and in hover text.
        color: The line's color, as a hexadecimal string.
        dash: Plotly's name of the line's dash style.
    """

    name: str
    color: str
    dash: str


class _SurfaceStyle(NamedTuple):
    """How a view draws a pair panel's surface and a variable's curve.

    Attributes:
        trace_type: The trace of a pair panel: a heat map of cells, or
            contours through the values at the grid lines.
        curve: The name and line of a diagonal panel's curve. The name is
            also what hover text and the diagonal panels' vertical axes call
            the plotted number.
    """

    trace_type: type[go.Heatmap] | type[go.Contour]
    curve: _LineStyle


class _ScenarioLineStyles(NamedTuple):
    """The color and dash style of every line of a scenario's curve figure.

    Each style is a pair (color, dash): the line's color as a hexadecimal
    string and Plotly's name of its dash style, or a list of dash lengths in
    pixels, which Plotly accepts in the same attribute.

    Attributes:
        marginal: The style of the marginal's curves.
        by_position: The style of each scenario's curves and marks, by the
            scenario's position in its batch, position 0 first. A single
            scenario takes position 0's.
    """

    marginal: tuple[str, str]
    by_position: tuple[tuple[str, str], ...]


class _Series(NamedTuple):
    """A series of lines in a scenario's curve figure, drawn in many panels.

    Attributes:
        name: The series' name, in the legend and in hover text.
        group: The series' legend group, which is its own whatever its name.
        color: The lines' color, as a hexadecimal string.
        dash: The lines' dash style.
    """

    name: str
    group: str
    color: str
    dash: str


class _CurvePanel(NamedTuple):
    """What every line of a variable's panel in a scenario figure shares.

    Attributes:
        label: The variable's label.
        number: The name of the number the panel's curves plot.
        marginal_y: The plotted number along the marginal's curve.
    """

    label: str
    number: str
    marginal_y: np.ndarray


# The fixed phrase by which a title names each view, family and scale. The
# phrases are documented, and no phrase is part of another, so a phrase found
# in a title names exactly one of them.
_VIEW_PHRASES: Final = {
    CopulaPlotOptions.PDF: "Density",
    CopulaPlotOptions.CDF: "Cumulative probability",
    CopulaPlotOptions.SF: "Survival probability",
    CopulaPlotOptions.SAMPLES: "Samples",
    CopulaPlotOptions.DEPENDENCE: "Kendall's tau",
}
_FAMILY_PHRASES: Final = {
    CopulaFamily.EMPIRICAL_BETA: "empirical beta copula",
    CopulaFamily.STUDENT_T: "Student-t copula",
}
_SCALE_PHRASES: Final = {
    CopulaPlotScale.DATA: "variables' own scales",
    CopulaPlotScale.COPULA: "copula scale",
}
# What a dependence view's title adds for a family whose values aren't the
# model's own Kendall's tau: the empirical beta family's are the tau-b of the
# ranks of the data it was fitted to.
_DEPENDENCE_VALUES_PHRASES: Final = {
    CopulaFamily.EMPIRICAL_BETA: "tau-b of the fitted data's ranks",
}

# Presentation values, not numerical tuning. The colors are from the
# Okabe-Ito palette, chosen for color-vision deficiency, and its neutral gray.
# The model's samples: blue circles. The user's data, overlaid on them:
# vermilion crosses, so the two differ by symbol as well as by color.
_MODEL_SERIES: Final = _MarkerStyle(name="model", color="#0072B2", symbol="circle")
_DATA_SERIES: Final = _MarkerStyle(name="data", color="#D55E00", symbol="x")
# A variable's own curve, over its histogram or alone in its diagonal panel:
# a solid gray line, named by the number it plots.
_CURVE_COLOR: Final = "#7F7F7F"
_DENSITY_CURVE: Final = _LineStyle(name="density", color=_CURVE_COLOR, dash="solid")
_CUMULATIVE_CURVE: Final = _LineStyle(
    name="cumulative probability", color=_CURVE_COLOR, dash="solid"
)
_SURVIVAL_CURVE: Final = _LineStyle(
    name="survival probability", color=_CURVE_COLOR, dash="solid"
)
# How each exact view draws: the density as a heat map of cells, a probability
# as contours through its values at the grid lines.
_SURFACE_STYLES: Final = {
    CopulaPlotOptions.PDF: _SurfaceStyle(go.Heatmap, _DENSITY_CURVE),
    CopulaPlotOptions.CDF: _SurfaceStyle(go.Contour, _CUMULATIVE_CURVE),
    CopulaPlotOptions.SF: _SurfaceStyle(go.Contour, _SURVIVAL_CURVE),
}
# The layout's one color axis, which every pair panel of an exact view names,
# and its sequential scale: perceptually uniform and readable in grayscale.
_COLOR_AXIS: Final = "coloraxis"
_SEQUENTIAL_COLORSCALE: Final = "Viridis"
# An exact view's legend sits inside the top right corner of the grid, where
# a pair grid has no panel, so it doesn't lie over the color bar on the right.
_LEGEND_IN_EMPTY_CORNER: Final = {
    "x": 1,
    "xanchor": "right",
    "y": 1,
    "yanchor": "top",
}
# The dependence view. Its diverging scale tells the signs apart for the
# common color-vision deficiencies, and is fixed to all the values Kendall's
# tau can take, so it is centered at 0 and a color means one value in every
# figure.
_DIVERGING_COLORSCALE: Final = "RdBu"
_TAU_RANGE: Final = (-1, 1)
# A cell's value as written in the cell: two decimals.
_TAU_CELL_TEXT: Final = "%{z:.2f}"
# Both axes hold the variables' positions and show a label at each one, so
# variables with equal labels stay apart. Plotly's name for such ticks:
_TICKS_AT_GIVEN_POSITIONS: Final = "array"
# A cell's hover text: its row's label, its column's label, which a cell's
# ``customdata`` holds in that order, and its value under the view's name.
_TAU_HOVER: Final = (
    "%{{customdata[0]}}, %{{customdata[1]}}<br>{view}: %{{z}}<extra></extra>"
)
# The matrix's rows run from the top, as a pair grid's do, so its diagonal
# runs from the top left.
_ROWS_FROM_THE_TOP: Final = "reversed"
# Marker diameter in pixels: small enough that thousands of points in a panel
# of an 8 by 8 grid still show the shape of the cloud.
_MARKER_SIZE: Final = 4
# Markers and histogram bars are half transparent, so overlapping points show
# as darker regions and a curve stays visible over its histogram.
_MARKER_OPACITY: Final = 0.5
_HISTOGRAM_OPACITY: Final = 0.5
# Plotly's normalization under which a histogram's bars have a total area of
# 1, so a density curve drawn over it is on the same vertical scale.
_DENSITY_NORMALIZATION: Final = "probability density"
# The title of a diagonal panel's vertical axis.
_DENSITY_AXIS_TITLE: Final = "density"
# Plotly's name for an automatic range that always reaches down to 0, which a
# diagonal panel's vertical axis takes: its density or probability is never
# negative, and a flat curve isn't stretched to fill the panel.
_FROM_ZERO: Final = "tozero"
# Pixels between a vertical axis' tick labels and its title. An inner panel's
# vertical axis title sits in the narrow gap between two columns of panels;
# set right against the tick labels, it stays out of the panel to its left.
_TITLE_AGAINST_TICKS: Final = 0
# A scenario's samples view states each fixed variable after the view's own
# phrases, as ``label = value``, the value to 6 significant digits with
# trailing zeros dropped.
_FIXED_VARIABLES_PREFIX: Final = "; "
_FIXED_VARIABLES_SEPARATOR: Final = ", "
_FIXED_VARIABLE: Final = "{label} = {value:.6g}"

# The lines of a scenario's curve figure: the marginal's curve and up to
# ``_PlotScenarios.MAX_SCENARIOS`` scenarios' curves and marks. No two share a
# color or a dash style, so they are told apart without color too. Plotly
# names six dash styles; scenarios 5 to 7 take lists of dash lengths. The
# colors are the Okabe-Ito palette, and the marginal is the neutral gray of a
# variable's own curve.
_SCENARIO_LINE_STYLES: Final = _ScenarioLineStyles(
    marginal=(_CURVE_COLOR, "solid"),
    by_position=(
        ("#0072B2", "dash"),
        ("#D55E00", "dot"),
        ("#009E73", "dashdot"),
        ("#CC79A7", "longdash"),
        ("#E69F00", "longdashdot"),
        ("#56B4E9", "12px,3px,3px,3px,3px,3px"),
        ("#000000", "2px,6px"),
        ("#F0E442", "16px,4px,2px,4px,2px,4px"),
    ),
)
# The legend names of the marginal's curve and of a scenario drawn alone.
_MARGINAL_NAME: Final = "marginal"
_LONE_SCENARIO_NAME: Final = "conditional"
# Legend groups go by series, not by name, so scenarios with one label, or a
# scenario labelled like the marginal, keep a legend entry each.
_MARGINAL_GROUP: Final = "marginal"
_SCENARIO_GROUP: Final = "scenario {position}"


def _title(
    view: CopulaPlotOptions, family: CopulaFamily, scale: CopulaPlotScale
) -> str:
    """Return the title of a view of a family on a scale.

    Args:
        view: The plot type.
        family: The copula family.
        scale: The scale the figure is drawn on.

    Returns:
        The three fixed phrases, as ``view: family, scale``.

    Example:
        >>> _title(
        ...     CopulaPlotOptions.SAMPLES,
        ...     CopulaFamily.EMPIRICAL_BETA,
        ...     CopulaPlotScale.DATA,
        ... )
        "Samples: empirical beta copula, variables' own scales"
    """
    phrases = (_VIEW_PHRASES[view], _FAMILY_PHRASES[family], _SCALE_PHRASES[scale])
    return "{}: {}, {}".format(*phrases)


def _dependence_title(family: CopulaFamily) -> str:
    """Return the title of a family's dependence view, which names no scale.

    Args:
        family: The copula family.

    Returns:
        The fixed phrases of the view and the family, and for the empirical
        beta family the phrase that says what its values are.

    Example:
        >>> _dependence_title(CopulaFamily.STUDENT_T)
        "Kendall's tau: Student-t copula"
        >>> _dependence_title(CopulaFamily.EMPIRICAL_BETA)
        "Kendall's tau: empirical beta copula, tau-b of the fitted data's ranks"
    """
    phrases = [_FAMILY_PHRASES[family]]
    if family in _DEPENDENCE_VALUES_PHRASES:
        phrases.append(_DEPENDENCE_VALUES_PHRASES[family])
    view = _VIEW_PHRASES[CopulaPlotOptions.DEPENDENCE]
    return f"{view}: {', '.join(phrases)}"


def _fixed_statement(fixed: Sequence[tuple[str, float]]) -> str:
    """Return what a title adds to state a scenario's fixed variables.

    Args:
        fixed: The fixed variables, as (label, value) pairs.

    Returns:
        Each variable as ``label = value``, in the order given, the value to 6
        significant digits with trailing zeros dropped, after a separator
        from the title's phrases; an empty string when nothing is fixed.

    Example:
        >>> _fixed_statement([("weeks", 14.0), ("cost", 0.123456789)])
        '; weeks = 14, cost = 0.123457'
        >>> _fixed_statement([])
        ''
    """
    if not fixed:
        return ""
    statements = [
        _FIXED_VARIABLE.format(label=label, value=value) for label, value in fixed
    ]
    return _FIXED_VARIABLES_PREFIX + _FIXED_VARIABLES_SEPARATOR.join(statements)


def _panels(num_variables: int) -> list[tuple[int, int]]:
    """List the panels of a pair grid in the order their traces are added.

    Args:
        num_variables: The number of variables k.

    Returns:
        Every (row, column) on or below the diagonal, counted from 0 at the
        top left: row by row, and each row from the left, so a row's pair
        panels come before its diagonal panel.

    Example:
        >>> _panels(2)
        [(0, 0), (1, 0), (1, 1)]
    """
    return [(row, column) for row in range(num_variables) for column in range(row + 1)]


def _horizontal_axis_id(figure: go.Figure, row: int, column: int) -> str:
    """Return the ID of a panel's horizontal axis, for example ``"x3"``.

    Args:
        figure: A figure made by ``make_subplots``.
        row: The panel's row, counted from 0 at the top.
        column: The panel's column, counted from 0 at the left.

    Returns:
        The ID other axes name to follow this axis: the one the panel's
        vertical axis is anchored to.
    """
    return figure.get_subplot(row + 1, column + 1).yaxis.anchor


def _pair_grid(labels: Sequence[str], title: str) -> go.Figure:
    """Build an empty pair grid: panels, matched axes, labels and a title.

    Each axis that shows a variable is titled with the variable's label, the
    inner panels' axes too, and follows the horizontal axis of the variable's
    diagonal panel. Every vertical axis' title sits right against its tick
    labels, so an inner one doesn't lie over the panel to its left.

    Args:
        labels: The variables' labels, one per variable, in grid order.
        title: The figure's title.

    Returns:
        A figure with no trace, with a panel at every (row, column) on or
        below the diagonal and none above it.

    Example:
        >>> figure = _pair_grid(["cost", "weeks"], "A title")
        >>> figure.layout.yaxis2.title.text, figure.layout.yaxis2.matches
        ('weeks', 'x3')
    """
    num_variables = len(labels)
    specs = [
        [{} if column <= row else None for column in range(num_variables)]
        for row in range(num_variables)
    ]
    figure = make_subplots(rows=num_variables, cols=num_variables, specs=specs)
    followed = [_horizontal_axis_id(figure, i, i) for i in range(num_variables)]
    for row, column in _panels(num_variables):
        cell = {"row": row + 1, "col": column + 1}
        figure.update_xaxes(title_text=labels[column], **cell)
        if column < row:
            figure.update_xaxes(matches=followed[column], **cell)
            figure.update_yaxes(title_text=labels[row], matches=followed[row], **cell)
    figure.update_yaxes(title_standoff=_TITLE_AGAINST_TICKS)
    figure.update_layout(title_text=title)
    return figure


def _diagonal_axes(figure: go.Figure, num_variables: int, title: str) -> None:
    """Title the vertical axis of every diagonal panel and draw it from 0.

    Plotly still chooses each axis' range from its traces, but the range
    reaches down to 0. A curve that is flat up to rounding, such as a uniform
    margin's density of 1 give or take 1e-12, then draws as a flat line with
    plain ticks, not as noise stretched over the whole panel.

    Args:
        figure: A pair grid.
        num_variables: The number of variables k.
        title: The name of the number the diagonal panels plot.
    """
    for i in range(num_variables):
        figure.update_yaxes(
            title_text=title, rangemode=_FROM_ZERO, row=i + 1, col=i + 1
        )


def _scatter_type(num_points: int) -> type[go.Scatter] | type[go.Scattergl]:
    """Choose the scatter trace type of a figure from its number of points.

    One figure uses one type for all its scatter traces.

    Args:
        num_points: The points of all the figure's scatters of points
            together. Histograms and curves aren't counted.

    Returns:
        ``go.Scattergl``, drawn with WebGL, above
        ``_PlotPairGrid.WEBGL_POINTS`` points, and ``go.Scatter`` otherwise.

    Example:
        >>> _scatter_type(_PlotPairGrid.WEBGL_POINTS.value).__name__
        'Scatter'
        >>> _scatter_type(_PlotPairGrid.WEBGL_POINTS.value + 1).__name__
        'Scattergl'
    """
    if num_points > _PlotPairGrid.WEBGL_POINTS.value:
        return go.Scattergl
    return go.Scatter


def _points(
    scatter_type: type[go.Scatter] | type[go.Scattergl],
    x: np.ndarray,
    y: np.ndarray,
    *,
    labels: tuple[str, str],
    series: _MarkerStyle,
) -> go.Scatter | go.Scattergl:
    """Build the scatter of one series in a pair panel.

    Hover text gives both variables' labels and values and the series' name.

    Args:
        scatter_type: The figure's scatter trace type.
        x: The horizontal variable's values, one per point.
        y: The vertical variable's values, one per point.
        labels: The horizontal and the vertical variable's labels.
        series: The series' name and marker.

    Returns:
        The trace, with every point as given.
    """
    x_label, y_label = labels
    return scatter_type(
        x=x,
        y=y,
        mode="markers",
        name=series.name,
        legendgroup=series.name,
        marker={
            "color": series.color,
            "symbol": series.symbol,
            "size": _MARKER_SIZE,
            "opacity": _MARKER_OPACITY,
        },
        hovertemplate=(
            f"{x_label}: %{{x}}<br>{y_label}: %{{y}}<extra>{series.name}</extra>"
        ),
    )


def _histogram(x: np.ndarray, series: _MarkerStyle) -> go.Histogram:
    """Build the histogram of one series in a variable's diagonal panel.

    The trace holds the values themselves and Plotly bins them when it draws,
    normalized to a density. It has Plotly's default hover text and no legend
    entry of its own: it is shown and hidden with its series' points.

    Args:
        x: The variable's values, one per sample.
        series: The series' name and color.

    Returns:
        The trace, with every value as given.
    """
    return go.Histogram(
        x=x,
        histnorm=_DENSITY_NORMALIZATION,
        name=series.name,
        legendgroup=series.name,
        showlegend=False,
        marker={"color": series.color},
        opacity=_HISTOGRAM_OPACITY,
    )


def _curve(
    scatter_type: type[go.Scatter] | type[go.Scattergl],
    x: np.ndarray,
    y: np.ndarray,
    *,
    label: str,
    line: _LineStyle,
) -> go.Scatter | go.Scattergl:
    """Build a curve in a variable's panel.

    Hover text gives the variable's label and value, the plotted number under
    the curve's name, and the curve's name.

    Args:
        scatter_type: The figure's scatter trace type.
        x: The variable's values along the curve.
        y: The plotted number at each value.
        label: The variable's label.
        line: The curve's name and line.

    Returns:
        The trace, with every point as given.
    """
    return scatter_type(
        x=x,
        y=y,
        mode="lines",
        name=line.name,
        legendgroup=line.name,
        line={"color": line.color, "dash": line.dash},
        hovertemplate=(
            f"{label}: %{{x}}<br>{line.name}: %{{y}}<extra>{line.name}</extra>"
        ),
    )


def _surface(
    style: _SurfaceStyle,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    labels: tuple[str, str],
) -> go.Heatmap | go.Contour:
    """Build the cells or the contours of one pair panel.

    The trace is colored by the layout's shared color axis and has no legend
    entry. Hover text gives both variables' labels, the position and the
    plotted number under its name.

    Args:
        style: The view's trace type and the name of the plotted number.
        x: The horizontal variable's grid lines, shape (G + 1,).
        y: The vertical variable's grid lines, shape (G + 1,).
        z: The plotted number, indexed by the vertical variable first: shape
            (G, G) for cells, whose edges are the grid lines, and
            (G + 1, G + 1) for contours, whose values sit on them.
        labels: The horizontal and the vertical variable's labels.

    Returns:
        The trace, with every number as given.
    """
    x_label, y_label = labels
    return style.trace_type(
        x=x,
        y=y,
        z=z,
        coloraxis=_COLOR_AXIS,
        showlegend=False,
        hovertemplate=(
            f"{x_label}: %{{x}}<br>{y_label}: %{{y}}"
            f"<br>{style.curve.name}: %{{z}}<extra></extra>"
        ),
    )


def _name_each_series_once(figure: go.Figure) -> None:
    """Give each legend group one legend entry, on the first trace in it.

    A series or a curve is drawn in many panels in one legend group. Its
    first trace gets the legend entry and the others none, and the entry
    shows and hides them all. A trace that was built without a legend entry
    stays without one.

    Args:
        figure: The figure, with all its traces added.
    """
    named: set[str] = set()
    for trace in figure.data:
        if trace.showlegend is False:
            continue
        trace.showlegend = trace.legendgroup not in named
        named.add(trace.legendgroup)


def samples_pair_grid(
    *,
    samples: np.ndarray,
    curve_x: np.ndarray,
    curve_density: np.ndarray,
    labels: Sequence[str],
    family: CopulaFamily,
    scale: CopulaPlotScale,
    fixed: Sequence[tuple[str, float]] = (),
    data: np.ndarray | None = None,
) -> go.Figure:
    """Build the samples view of k variables as a pair grid.

    Each pair panel is a scatter of every sample. Each diagonal panel is a
    histogram of that variable's samples, normalized to a density, under the
    variable's density curve. With ``data``, each pair panel also scatters
    every data row, after the samples, as a second series with its own name,
    color and marker symbol; each diagonal panel then shows the data's
    histogram in place of the samples', under the same curve. Every scatter
    and curve is a ``go.Scattergl`` when the pair panels hold more than
    ``_PlotPairGrid.WEBGL_POINTS`` points together ((n + m) times the
    k(k - 1)/2 pair panels, for n samples and m data rows), and a
    ``go.Scatter`` otherwise. One variable is a single panel: its histogram
    under its curve. The figure has no color bar, and it isn't displayed.

    Args:
        samples: The samples, shape (n, k) and float64: one row per sample
            and one column per variable.
        curve_x: Each variable's values along its density curve, shape
            (k, P): row i is variable i's.
        curve_density: Each variable's density at ``curve_x``, shape (k, P).
        labels: The variables' labels, k strings.
        family: The copula family the title names.
        scale: The scale the title names.
        fixed: A scenario's fixed variables, which the grid doesn't show, as
            (label, value) pairs. They change only the title. Empty for a
            joint model.
        data: The user's data to overlay, shape (m, k) and float64, on the
            scale drawn, with any number of rows; None for none.

    Returns:
        A new figure whose title holds the fixed phrases of the samples view,
        the family and the scale, and then each fixed variable, in the order
        given, as ``label = value`` with the value to 6 significant digits.

    Example:
        >>> import numpy as np
        >>> from metalog_jax.copula import _figures
        >>> from metalog_jax.copula import CopulaPlotScale
        >>> from metalog_jax.copula.enums import CopulaFamily
        >>> figure = _figures.samples_pair_grid(
        ...     samples=np.array([[0.2, 0.9], [0.5, 0.4], [0.7, 0.1]]),
        ...     curve_x=np.array([[0.0, 1.0], [0.0, 1.0]]),
        ...     curve_density=np.ones((2, 2)),
        ...     labels=["cost", "weeks"],
        ...     family=CopulaFamily.STUDENT_T,
        ...     scale=CopulaPlotScale.COPULA,
        ... )
        >>> figure.layout.title.text
        'Samples: Student-t copula, copula scale'
        >>> [type(trace).__name__ for trace in figure.data]
        ['Histogram', 'Scatter', 'Scatter', 'Histogram', 'Scatter']
        >>> [trace.name for trace in figure.data if trace.showlegend]
        ['density', 'model']
        >>> _figures.samples_pair_grid(
        ...     samples=np.array([[0.2], [0.5], [0.7]]),
        ...     curve_x=np.array([[0.0, 1.0]]),
        ...     curve_density=np.ones((1, 2)),
        ...     labels=["cost"],
        ...     family=CopulaFamily.STUDENT_T,
        ...     scale=CopulaPlotScale.DATA,
        ...     fixed=[("weeks", 14.0)],
        ... ).layout.title.text
        "Samples: Student-t copula, variables' own scales; weeks = 14"
        >>> figure = _figures.samples_pair_grid(
        ...     samples=np.array([[0.2, 0.9], [0.5, 0.4], [0.7, 0.1]]),
        ...     curve_x=np.array([[0.0, 1.0], [0.0, 1.0]]),
        ...     curve_density=np.ones((2, 2)),
        ...     labels=["cost", "weeks"],
        ...     family=CopulaFamily.STUDENT_T,
        ...     scale=CopulaPlotScale.COPULA,
        ...     data=np.array([[0.25, 0.75]]),
        ... )
        >>> [trace.name for trace in figure.data]
        ['data', 'density', 'model', 'data', 'data', 'density']
        >>> [type(trace).__name__ for trace in figure.data]
        ['Histogram', 'Scatter', 'Scatter', 'Scatter', 'Histogram', 'Scatter']
    """
    series = [(samples, _MODEL_SERIES)]
    if data is not None:
        series.append((data, _DATA_SERIES))
    # The diagonal's histogram is the data's when there is data.
    histogram_values, histogram_series = series[-1]
    num_variables = samples.shape[1]
    num_pairs = num_variables * (num_variables - 1) // 2
    num_points = sum(len(values) for values, _ in series)
    scatter_type = _scatter_type(num_points * num_pairs)
    title = _title(CopulaPlotOptions.SAMPLES, family, scale) + _fixed_statement(fixed)
    figure = _pair_grid(labels, title)
    _diagonal_axes(figure, num_variables, _DENSITY_AXIS_TITLE)
    for row, column in _panels(num_variables):
        if column < row:
            traces = [
                _points(
                    scatter_type,
                    values[:, column],
                    values[:, row],
                    labels=(labels[column], labels[row]),
                    series=style,
                )
                for values, style in series
            ]
        else:
            traces = [
                _histogram(histogram_values[:, column], histogram_series),
                _curve(
                    scatter_type,
                    curve_x[row],
                    curve_density[row],
                    label=labels[row],
                    line=_DENSITY_CURVE,
                ),
            ]
        figure.add_traces(traces, rows=row + 1, cols=column + 1)
    _name_each_series_once(figure)
    return figure


def exact_pair_grid(
    *,
    view: CopulaPlotOptions,
    lines: np.ndarray,
    values: np.ndarray,
    curve_x: np.ndarray,
    curve_y: np.ndarray,
    labels: Sequence[str],
    family: CopulaFamily,
    scale: CopulaPlotScale,
) -> go.Figure:
    """Build the density, cumulative or survival view of k variables.

    Each pair panel is one trace on the two variables' grid lines: in the
    density view a ``go.Heatmap`` of G by G cells between the lines, and in
    the cumulative and survival views a ``go.Contour`` through the values at
    the lines. Each diagonal panel is the variable's own curve of that kind,
    alone. Every pair panel is colored by one Viridis color axis, whose color
    bar is titled with the view's phrase, so equal colors mean equal numbers
    in every panel. The figure isn't displayed.

    Args:
        view: The plot type: ``PDF``, ``CDF`` or ``SF``.
        lines: Each variable's grid lines on the scale drawn, shape
            (k, G + 1) and float64: row i is variable i's.
        values: The plotted number of every pair, with ``values[i, j, a, b]``
            at variable i's position a and variable j's position b. For
            ``PDF``, each cell's density, shape (k, k, G, G). For ``CDF`` and
            ``SF``, the probability at the grid lines, shape
            (k, k, G + 1, G + 1).
        curve_x: Each variable's values along its curve, shape (k, P).
        curve_y: Each variable's own density, cumulative probability or
            survival probability at ``curve_x``, shape (k, P).
        labels: The variables' labels, k strings.
        family: The copula family the title names.
        scale: The scale the title names.

    Returns:
        A new figure whose title holds the fixed phrases of the view, the
        family and the scale.

    Example:
        >>> import numpy as np
        >>> from metalog_jax.copula import _figures
        >>> from metalog_jax.copula import CopulaPlotOptions, CopulaPlotScale
        >>> from metalog_jax.copula.enums import CopulaFamily
        >>> figure = _figures.exact_pair_grid(
        ...     view=CopulaPlotOptions.PDF,
        ...     lines=np.array([[0.0, 0.5, 1.0], [0.0, 0.5, 1.0]]),
        ...     values=np.ones((2, 2, 2, 2)),
        ...     curve_x=np.array([[0.0, 1.0], [0.0, 1.0]]),
        ...     curve_y=np.ones((2, 2)),
        ...     labels=["cost", "weeks"],
        ...     family=CopulaFamily.STUDENT_T,
        ...     scale=CopulaPlotScale.COPULA,
        ... )
        >>> figure.layout.title.text
        'Density: Student-t copula, copula scale'
        >>> [type(trace).__name__ for trace in figure.data]
        ['Scatter', 'Heatmap', 'Scatter']
        >>> figure.layout.coloraxis.colorbar.title.text
        'Density'
    """
    num_variables = len(labels)
    style = _SURFACE_STYLES[view]
    figure = _pair_grid(labels, _title(view, family, scale))
    _diagonal_axes(figure, num_variables, style.curve.name)
    for row, column in _panels(num_variables):
        if column < row:
            trace = _surface(
                style,
                lines[column],
                lines[row],
                values[row, column],
                labels=(labels[column], labels[row]),
            )
        else:
            trace = _curve(
                go.Scatter,
                curve_x[row],
                curve_y[row],
                label=labels[row],
                line=style.curve,
            )
        figure.add_trace(trace, row=row + 1, col=column + 1)
    color_axis = {
        "colorscale": _SEQUENTIAL_COLORSCALE,
        "colorbar": {"title": {"text": _VIEW_PHRASES[view]}},
    }
    figure.update_layout({_COLOR_AXIS: color_axis}, legend=_LEGEND_IN_EMPTY_CORNER)
    _name_each_series_once(figure)
    return figure


def _scenario_panel(variable: int) -> tuple[int, int]:
    """Return where a variable's panel is in a scenario's curve figure.

    Args:
        variable: The variable's position among the plotted variables.

    Returns:
        The panel's row and column, counted from 0 at the top left: the
        panels fill rows of ``_PlotScenarios.SCENARIO_COLUMNS``, each from the
        left.

    Example:
        >>> _scenario_panel(5)
        (1, 1)
    """
    return divmod(variable, _PlotScenarios.SCENARIO_COLUMNS.value)


def _scenario_grid(labels: Sequence[str], number: str, title: str) -> go.Figure:
    """Build the empty wrapped grid of a scenario's curve figure.

    Variable i's panel is in row i // C and column i % C, counted from 0 at
    the top left, where C is ``_PlotScenarios.SCENARIO_COLUMNS``. The last row
    has no panel after the last variable's.

    Args:
        labels: The variables' labels, k strings.
        number: The name of the number the curves plot, which titles every
            panel's vertical axis.
        title: The figure's title.

    Returns:
        A figure with no trace and one panel per variable, whose horizontal
        axis is titled with the variable's label.

    Example:
        >>> figure = _scenario_grid(["cost", "weeks"], "density", "A title")
        >>> figure.layout.xaxis2.title.text, figure.layout.yaxis2.title.text
        ('weeks', 'density')
    """
    num_variables = len(labels)
    across = min(num_variables, _PlotScenarios.SCENARIO_COLUMNS.value)
    num_rows = -(-num_variables // across)
    specs = [
        [
            {} if row * across + column < num_variables else None
            for column in range(across)
        ]
        for row in range(num_rows)
    ]
    figure = make_subplots(rows=num_rows, cols=across, specs=specs)
    for variable, label in enumerate(labels):
        row, column = _scenario_panel(variable)
        cell = {"row": row + 1, "col": column + 1}
        figure.update_xaxes(title_text=label, **cell)
        figure.update_yaxes(title_text=number, **cell)
    figure.update_layout(title_text=title)
    return figure


def _scenario_series(names: Sequence[str]) -> list[_Series]:
    """Give each scenario of a batch its legend group and line style.

    Args:
        names: The scenarios' names, in the batch's order.

    Returns:
        Each scenario's series, styled and grouped by its position.

    Example:
        >>> _scenario_series(["low", "low"])[1]
        _Series(name='low', group='scenario 1', color='#D55E00', dash='dot')
    """
    styles = _SCENARIO_LINE_STYLES.by_position
    return [
        _Series(name, _SCENARIO_GROUP.format(position=position), *styles[position])
        for position, name in enumerate(names)
    ]


def _series_line(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    series: _Series,
    hover: str,
) -> go.Scatter:
    """Build one line of a series in a scenario's curve figure.

    Args:
        x: The line's horizontal positions.
        y: The line's heights.
        series: The series' name, legend group and line.
        hover: The line's hover template.

    Returns:
        The trace, with every point as given.
    """
    return go.Scatter(
        x=x,
        y=y,
        mode="lines",
        name=series.name,
        legendgroup=series.group,
        line={"color": series.color, "dash": series.dash},
        hovertemplate=hover,
    )


def _curve_hover(panel: _CurvePanel, name: str) -> str:
    """Return a curve's hover template in a scenario's curve figure.

    Args:
        panel: The variable's label and the name of the plotted number.
        name: The curve's name.

    Returns:
        The variable's label and value, the plotted number under its name,
        and the curve's name.

    Example:
        >>> _curve_hover(_CurvePanel("cost", "density", np.ones(2)), "marginal")
        'cost: %{x}<br>density: %{y}<extra>marginal</extra>'
    """
    return f"{panel.label}: %{{x}}<br>{panel.number}: %{{y}}<extra>{name}</extra>"


def _marked_values(mode: int, lower: float, upper: float) -> list[float]:
    """List where a scenario marks a variable's panel.

    Args:
        mode: How the scenario conditions the variable, a ``ConditionMode``
            value.
        lower: The fixed value of an ``EQUAL`` variable, or an interval's
            lower end.
        upper: An interval's upper end.

    Returns:
        The fixed value of an ``EQUAL`` variable, the finite ends of an
        ``INTERVAL`` variable, lower first, and nothing for a ``FREE`` one.

    Example:
        >>> _marked_values(ConditionMode.INTERVAL.value, -np.inf, 12.0)
        [12.0]
        >>> _marked_values(ConditionMode.FREE.value, 1.0, 2.0)
        []
    """
    if mode == ConditionMode.EQUAL:
        return [lower]
    if mode == ConditionMode.INTERVAL:
        return [end for end in (lower, upper) if np.isfinite(end)]
    return []


def _scenario_lines(
    curve: tuple[np.ndarray, np.ndarray],
    condition: tuple[int, float, float],
    *,
    panel: _CurvePanel,
    series: _Series,
) -> list[go.Scatter]:
    """Build one scenario's curve and marks in a variable's panel.

    A mark is a vertical line from the lowest to the highest point of the
    marginal's curve and the scenario's own curve in the panel, so it doesn't
    depend on the other scenarios of a batch.

    Args:
        curve: The scenario's curve, as its horizontal positions and heights.
            Ignored for an ``EQUAL`` variable, which has no curve.
        condition: The variable's ``ConditionMode`` value and its lower and
            upper entries, as the scenario stores them.
        panel: What every line of the panel shares.
        series: The scenario's series.

    Returns:
        The scenario's curve, unless the variable is ``EQUAL``, and then a
        mark at each value ``_marked_values`` lists.
    """
    mode, lower, upper = condition
    lines = []
    heights = [panel.marginal_y]
    if mode != ConditionMode.EQUAL:
        x, y = curve
        lines.append(
            _series_line(x, y, series=series, hover=_curve_hover(panel, series.name))
        )
        heights.append(y)
    span = [float(min(map(np.min, heights))), float(max(map(np.max, heights)))]
    mark_hover = f"{panel.label}: %{{x}}<extra>{series.name}</extra>"
    lines.extend(
        _series_line([value, value], span, series=series, hover=mark_hover)
        for value in _marked_values(mode, lower, upper)
    )
    return lines


def scenario_curves(
    *,
    view: CopulaPlotOptions,
    marginal_x: np.ndarray,
    marginal_y: np.ndarray,
    conditional_x: np.ndarray,
    conditional_y: np.ndarray,
    modes: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    labels: Sequence[str],
    family: CopulaFamily,
    scenario_labels: Sequence[str] | None = None,
) -> go.Figure:
    """Build the density, cumulative or survival view of S scenarios' variables.

    One panel per variable, ``_PlotScenarios.SCENARIO_COLUMNS`` across and as
    many rows as needed, filled row by row from the top left. A panel shows
    the variable's marginal curve and then each scenario's lines, scenario by
    scenario: for a ``FREE`` variable its conditional curve, for an
    ``INTERVAL`` variable that curve and a vertical mark at each finite end,
    and for an ``EQUAL`` variable a mark at the value and no curve. A mark
    spans the marginal's curve and the scenario's own, so a scenario of a
    batch is drawn as it is drawn alone. Every line is a ``go.Scatter``. The
    marginal is solid gray, and each scenario has the color and dash style of
    its position in the batch, a single scenario position 0's, on its curves
    and marks alike. The legend has one entry for the marginal and one per
    scenario, each showing and hiding all its lines. The figure has no color
    bar, and it isn't displayed.

    Args:
        view: The plot type: ``PDF``, ``CDF`` or ``SF``.
        marginal_x: Each variable's values along its marginal curve, shape
            (k, P) and float64.
        marginal_y: The marginal's density, cumulative or survival probability
            at ``marginal_x``, shape (k, P).
        conditional_x: Each scenario's values along each variable's
            conditional curve, shape (S, k, P). A single scenario keeps the
            leading axis, of length 1.
        conditional_y: The conditional density, cumulative or survival
            probability at ``conditional_x``, shape (S, k, P).
        modes: Each scenario's ``ConditionMode`` value of each variable,
            shape (S, k).
        lower: The fixed value of an ``EQUAL`` variable and the lower end of
            an ``INTERVAL`` one, shape (S, k).
        upper: The upper end of an ``INTERVAL`` variable, shape (S, k).
        labels: The variables' labels, k strings.
        family: The copula family the title names.
        scenario_labels: The scenarios' names, S strings, or None for a
            single scenario, which is named "conditional".

    Returns:
        A new figure whose title holds the fixed phrases of the view, the
        family and the variables' own scales.

    Example:
        >>> import numpy as np
        >>> from metalog_jax.copula import _figures
        >>> from metalog_jax.copula import CopulaPlotOptions
        >>> from metalog_jax.copula.enums import ConditionMode, CopulaFamily
        >>> free, equal = ConditionMode.FREE.value, ConditionMode.EQUAL.value
        >>> figure = _figures.scenario_curves(
        ...     view=CopulaPlotOptions.CDF,
        ...     marginal_x=np.array([[0.0, 1.0], [0.0, 1.0]]),
        ...     marginal_y=np.array([[0.1, 0.9], [0.1, 0.9]]),
        ...     conditional_x=np.array([[[0.2, 0.8], [0.0, 1.0]]]),
        ...     conditional_y=np.array([[[0.1, 0.9], [0.1, 0.9]]]),
        ...     modes=np.array([[free, equal]]),
        ...     lower=np.array([[0.0, 0.5]]),
        ...     upper=np.array([[0.0, 0.0]]),
        ...     labels=["cost", "weeks"],
        ...     family=CopulaFamily.STUDENT_T,
        ... )
        >>> figure.layout.title.text
        "Cumulative probability: Student-t copula, variables' own scales"
        >>> [trace.name for trace in figure.data]
        ['marginal', 'conditional', 'marginal', 'conditional']
        >>> [trace.line.dash for trace in figure.data[:2]]
        ['solid', 'dash']
        >>> figure.data[3].x
        (0.5, 0.5)
    """
    names = [_LONE_SCENARIO_NAME] if scenario_labels is None else scenario_labels
    number = _SURFACE_STYLES[view].curve.name
    title = _title(view, family, CopulaPlotScale.DATA)
    figure = _scenario_grid(labels, number, title)
    color, dash = _SCENARIO_LINE_STYLES.marginal
    marginal = _Series(_MARGINAL_NAME, _MARGINAL_GROUP, color, dash)
    batch = list(enumerate(_scenario_series(names)))
    for variable, label in enumerate(labels):
        panel = _CurvePanel(label, number, marginal_y[variable])
        hover = _curve_hover(panel, marginal.name)
        lines = [
            _series_line(
                marginal_x[variable], panel.marginal_y, series=marginal, hover=hover
            )
        ]
        for scenario, series in batch:
            curve = (
                conditional_x[scenario, variable],
                conditional_y[scenario, variable],
            )
            condition = (
                int(modes[scenario, variable]),
                float(lower[scenario, variable]),
                float(upper[scenario, variable]),
            )
            lines += _scenario_lines(curve, condition, panel=panel, series=series)
        row, column = _scenario_panel(variable)
        figure.add_traces(lines, rows=row + 1, cols=column + 1)
    _name_each_series_once(figure)
    return figure


def _label_axis(labels: Sequence[str]) -> dict[str, object]:
    """Return the layout of a matrix axis that shows labels at positions.

    Args:
        labels: The variables' labels, in the order of their positions.

    Returns:
        The properties of an axis with one tick per variable, at the
        variable's position, 0 for the first, with its label as the tick's
        text. Equal labels are two ticks.

    Example:
        >>> _label_axis(["cost", "cost"])["tickvals"]
        [0, 1]
        >>> _label_axis(["cost", "cost"])["ticktext"]
        ['cost', 'cost']
    """
    return {
        "tickmode": _TICKS_AT_GIVEN_POSITIONS,
        "tickvals": list(range(len(labels))),
        "ticktext": list(labels),
    }


def _cell_labels(labels: Sequence[str]) -> list[list[list[str]]]:
    """Return the row label and the column label of every cell of a matrix.

    Args:
        labels: The variables' labels, in the order of their positions.

    Returns:
        A k by k nested list whose entry ``[row][column]`` is the two labels
        ``[labels[row], labels[column]]``: what a cell's hover text names.

    Example:
        >>> _cell_labels(["cost", "weeks"])[1][0]
        ['weeks', 'cost']
    """
    return [[[row, column] for column in labels] for row in labels]


def dependence_matrix(
    *, tau: np.ndarray, labels: Sequence[str], family: CopulaFamily
) -> go.Figure:
    """Build the dependence view: Kendall's tau of every pair, as one matrix.

    The figure is one ``go.Heatmap`` with a row and a column per variable, in
    the order given, the first row at the top. Both axes hold the variables'
    positions, 0 to k - 1, as the trace's ``x`` and ``y``, and show each
    variable's label as the tick text at its position, so variables with
    equal labels keep a row and a column each. Its diverging RdBu color scale
    is fixed to [-1, 1] and its color bar is titled "Kendall's tau". Hover
    text gives a cell's two labels, read from the trace's ``customdata``
    (``customdata[row][column]`` is the row's label and then the column's),
    and its value, and the value is also written in the cell, to two
    decimals, when there are at most ``_PlotPairGrid.MAX_PAIR_VARIABLES``
    variables. The figure isn't displayed.

    Args:
        tau: Kendall's tau of every pair of variables, shape (k, k) and
            float64: symmetric, with a diagonal of 1.
        labels: The variables' labels, k strings, which need not differ.
        family: The copula family the title names.

    Returns:
        A new figure whose title holds the fixed phrases of the dependence
        view and the family and names no scale. For the empirical beta
        family it also says that the values are the tau-b of the fitted
        data's ranks.

    Example:
        >>> import numpy as np
        >>> from metalog_jax.copula import _figures
        >>> from metalog_jax.copula.enums import CopulaFamily
        >>> figure = _figures.dependence_matrix(
        ...     tau=np.array([[1.0, 0.4], [0.4, 1.0]]),
        ...     labels=["cost", "weeks"],
        ...     family=CopulaFamily.STUDENT_T,
        ... )
        >>> figure.layout.title.text
        "Kendall's tau: Student-t copula"
        >>> [type(trace).__name__ for trace in figure.data]
        ['Heatmap']
        >>> figure.data[0].texttemplate
        '%{z:.2f}'
        >>> figure.layout.xaxis.ticktext
        ('cost', 'weeks')
        >>> figure.data[0].x
        (0, 1)
    """
    names = list(labels)
    axis = _label_axis(names)
    view = _VIEW_PHRASES[CopulaPlotOptions.DEPENDENCE]
    written = len(names) <= _PlotPairGrid.MAX_PAIR_VARIABLES.value
    lowest, highest = _TAU_RANGE
    heat_map = go.Heatmap(
        x=axis["tickvals"],
        y=axis["tickvals"],
        z=tau,
        customdata=_cell_labels(names),
        zmin=lowest,
        zmax=highest,
        colorscale=_DIVERGING_COLORSCALE,
        colorbar={"title": {"text": view}},
        texttemplate=_TAU_CELL_TEXT if written else None,
        hovertemplate=_TAU_HOVER.format(view=view),
    )
    figure = go.Figure(heat_map)
    figure.update_layout(
        title_text=_dependence_title(family),
        xaxis=axis,
        yaxis={**axis, "autorange": _ROWS_FROM_THE_TOP},
    )
    return figure
