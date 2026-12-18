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
from types import ModuleType
from typing import Any

import numpy as np
import plotly.graph_objects as go
from absl.testing import absltest, parameterized

from metalog_jax.copula.enums import (
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
    _PlotPairGrid,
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


if __name__ == "__main__":
    absltest.main()
