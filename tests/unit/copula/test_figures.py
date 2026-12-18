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

from metalog_jax.copula.enums import CopulaFamily, CopulaPlotScale, _PlotPairGrid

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


if __name__ == "__main__":
    absltest.main()
