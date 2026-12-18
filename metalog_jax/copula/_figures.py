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
moves the others with it. A diagonal panel's vertical axis is a density and
follows nothing.

Equal inputs give figures with an equal ``to_dict()``: the traces are added in
a fixed order (the panels row by row from the top, each row from the left, so
by variable, and within a panel by series) and no trace has a generated ID.

The layout (the grid, the matched axes, the axis labels, the title and the
legend) is kept apart from the traces of any one view, so that a further view
on the same grid adds its own traces and reuses the layout.

A label is written into hover text as it is given, so a label that holds a
Plotly hover directive such as ``%{x}`` is filled in by Plotly.

Classes:
    _MarkerStyle: The name and marker of a series of points (private).
    _LineStyle: The name and line of a curve (private).

Functions:
    samples_pair_grid: The samples view: scatters, histograms and curves.
    _title: The title of a view of a family on a scale (private).
    _panels: The panels of a pair grid, in drawing order (private).
    _horizontal_axis_id: The ID of a panel's horizontal axis (private).
    _pair_grid: An empty pair grid with matched, labelled axes (private).
    _label_density_axes: Title the diagonal panels' vertical axes (private).
    _scatter_type: The scatter trace type for a number of points (private).
    _points: The scatter of one series in a pair panel (private).
    _histogram: The histogram of one series in a diagonal panel (private).
    _curve: A curve in a variable's panel (private).
    _name_each_series_once: Give each trace name one legend entry (private).

See Also:
    metalog_jax.copula.plot: Validates a plot's arguments and shows the figure.
    metalog_jax.copula.enums: ``_PlotPairGrid``, the limits used here.
    plotly.subplots.make_subplots: The grid of panels.
"""

from collections.abc import Sequence
from typing import Final, NamedTuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from metalog_jax.copula.enums import (
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
    _PlotPairGrid,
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


# The fixed phrase by which a title names each view, family and scale. The
# phrases are documented, and no phrase is part of another, so a phrase found
# in a title names exactly one of them.
_VIEW_PHRASES: Final = {
    CopulaPlotOptions.SAMPLES: "Samples",
}
_FAMILY_PHRASES: Final = {
    CopulaFamily.EMPIRICAL_BETA: "empirical beta copula",
    CopulaFamily.STUDENT_T: "Student-t copula",
}
_SCALE_PHRASES: Final = {
    CopulaPlotScale.DATA: "variables' own scales",
    CopulaPlotScale.COPULA: "copula scale",
}

# Presentation values, not numerical tuning. The colors are from the
# Okabe-Ito palette, chosen for color-vision deficiency, and its neutral gray.
# The model's samples: blue circles.
_MODEL_SERIES: Final = _MarkerStyle(name="model", color="#0072B2", symbol="circle")
# A variable's own density over its histogram: a solid gray line.
_DENSITY_CURVE: Final = _LineStyle(name="density", color="#7F7F7F", dash="solid")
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
    diagonal panel.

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
    figure.update_layout(title_text=title)
    return figure


def _label_density_axes(figure: go.Figure, num_variables: int) -> None:
    """Title the vertical axis of every diagonal panel as a density.

    Args:
        figure: A pair grid whose diagonal panels show densities.
        num_variables: The number of variables k.
    """
    for i in range(num_variables):
        figure.update_yaxes(title_text=_DENSITY_AXIS_TITLE, row=i + 1, col=i + 1)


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


def _name_each_series_once(figure: go.Figure) -> None:
    """Give each trace name one legend entry, on the first trace with it.

    A series or a curve is drawn in many panels under one name. Its first
    trace gets the legend entry and the others none, and since they share a
    legend group the entry shows and hides them all. A trace that was built
    without a legend entry stays without one.

    Args:
        figure: The figure, with all its traces added.
    """
    named: set[str] = set()
    for trace in figure.data:
        if trace.showlegend is False:
            continue
        trace.showlegend = trace.name not in named
        named.add(trace.name)


def samples_pair_grid(
    *,
    samples: np.ndarray,
    curve_x: np.ndarray,
    curve_density: np.ndarray,
    labels: Sequence[str],
    family: CopulaFamily,
    scale: CopulaPlotScale,
) -> go.Figure:
    """Build the samples view of k variables as a pair grid.

    Each pair panel is a scatter of every sample. Each diagonal panel is a
    histogram of that variable's samples, normalized to a density, under the
    variable's density curve. Every scatter and curve is a ``go.Scattergl``
    when the pair panels hold more than ``_PlotPairGrid.WEBGL_POINTS`` points
    together (n times the k(k - 1)/2 pair panels), and a ``go.Scatter``
    otherwise. The figure has no color bar, and it isn't displayed.

    Args:
        samples: The samples, shape (n, k) and float64: one row per sample
            and one column per variable.
        curve_x: Each variable's values along its density curve, shape
            (k, P): row i is variable i's.
        curve_density: Each variable's density at ``curve_x``, shape (k, P).
        labels: The variables' labels, k strings.
        family: The copula family the title names.
        scale: The scale the title names.

    Returns:
        A new figure whose title holds the fixed phrases of the samples view,
        the family and the scale.

    Example:
        >>> import numpy as np
        >>> from metalog_jax.copula import _figures
        >>> from metalog_jax.copula.enums import CopulaFamily, CopulaPlotScale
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
    """
    num_samples, num_variables = samples.shape
    num_pairs = num_variables * (num_variables - 1) // 2
    scatter_type = _scatter_type(num_samples * num_pairs)
    figure = _pair_grid(labels, _title(CopulaPlotOptions.SAMPLES, family, scale))
    _label_density_axes(figure, num_variables)
    for row, column in _panels(num_variables):
        x = samples[:, column]
        if column < row:
            traces = [
                _points(
                    scatter_type,
                    x,
                    samples[:, row],
                    labels=(labels[column], labels[row]),
                    series=_MODEL_SERIES,
                )
            ]
        else:
            traces = [
                _histogram(x, _MODEL_SERIES),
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
