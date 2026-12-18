# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: plots.

- the samples view's points are the model's own samples for the same sampling
  settings, bit for bit and in sampling order, on either scale;
- the density view's cells are finite and non-negative;
- the cumulative view's values are probabilities that don't decrease along
  either axis, and the survival view's are probabilities that don't increase,
  up to the family's accuracy between neighbours.

A figure's panels are found by where their axes sit, not by trace order or axis
numbering: a trace's axes give its panel's column (the start of the x axis's
domain, left to right) and row (the start of the y axis's domain, top to
bottom). The pair panel in row r and column c, c < r, has the c-th plotted
variable across and the r-th up. It holds one trace of the view's kind: a
scatter in the samples view, a heat map of the cells in the density view, and
a contour trace on the grid lines in the cumulative and survival views.

The plot arguments come from ``strategies``: the scale, the plotted columns,
their labels, the sampling settings and the resolution each come from a short
fixed list, so compilation stays bounded. The model is the fixed marginal mix of
copula_helpers.py, a column of each boundedness type, so a drawn selection of
columns covers the boundedness types, and the dataset draws the term order.

The root conftest.py makes ``fig.show()`` display nothing.

copula_helpers.py describes the datasets, fits and shared settings.
"""

import itertools

import numpy as np
import plotly.graph_objects as go
from absl.testing import absltest, parameterized
from hypothesis import given
from hypothesis import strategies as st

from metalog_jax.copula.enums import (
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
)
from tests.property import strategies
from tests.property.copula_helpers import (
    _FIXED_BOUNDEDNESS,
    _FIXED_METHODS,
    _FIXED_MIX_DATASETS,
    FEW,
    _fit_dataset,
)

# The plotted columns of the fixed marginal mix, in a drawn order
_PLOTTED_VARIABLES = strategies.copula_plot_variables(len(_FIXED_BOUNDEDNESS))

# A subplot axis with no domain of its own spans the whole figure
_WHOLE_FIGURE = (0.0, 1.0)

_SCATTER_TYPES = (go.Scatter, go.Scattergl)

# The scale, plotted columns and resolution of a view drawn on a grid of cells
_GRID_REQUESTS = st.fixed_dictionaries(
    {
        "scale": strategies.copula_plot_scales(),
        "variables": _PLOTTED_VARIABLES,
        "resolution": strategies.copula_plot_resolutions(),
    }
)

# How far a plotted cumulative value may fall below its neighbour, and a
# survival value rise above it: the family's accuracy for those values, since
# two neighbours that each carry that error can swap order by about as much
# where the surface is flat. Absolute 1e-10 for the empirical beta copula,
# whose values are means of exact beta probabilities, and absolute 1e-9 for
# the Student-t copula, whose values come from quadrature.
_NEIGHBOUR_TOLERANCE = {
    CopulaFamily.EMPIRICAL_BETA: 1e-10,
    CopulaFamily.STUDENT_T: 1e-9,
}

# The two axes of a pair panel's values: Plotly's z[row][column] holds the value
# at the row-th y and the column-th x, so axis 0 runs up and axis 1 across
_PANEL_AXES = (0, 1)


def _domain_start(figure, kind, reference):
    """Where a trace's x or y axis starts in the figure.

    Args:
        figure: The figure.
        kind: ``"x"`` or ``"y"``.
        reference: The trace's ``xaxis`` or ``yaxis``, such as ``"x3"``; None
            for the first axis.

    Returns:
        float: The start of the axis's domain, 0 for an axis without one.
    """
    number = (reference or kind)[len(kind) :]
    domain = figure.layout[f"{kind}axis{number}"].domain or _WHOLE_FIGURE
    return float(domain[0])


def _panel_traces(figure, trace_types):
    """The traces of the given types, by panel.

    Args:
        figure: A pair grid.
        trace_types: The trace classes to keep.

    Returns:
        dict[tuple[int, int], list]: Each panel's traces of those types, keyed
            by (row, column) counted from the top left. Rows and columns are
            numbered over every trace's panel, so the diagonal's traces count.
    """
    starts = [
        (
            _domain_start(figure, "x", trace.xaxis),
            _domain_start(figure, "y", trace.yaxis),
            trace,
        )
        for trace in figure.data
    ]
    columns = sorted({x_start for x_start, _, _ in starts})
    rows = sorted({y_start for _, y_start, _ in starts}, reverse=True)
    traces = {}
    for x_start, y_start, trace in starts:
        if isinstance(trace, trace_types):
            panel = (rows.index(y_start), columns.index(x_start))
            traces.setdefault(panel, []).append(trace)
    return traces


def _scatter_points(figure):
    """The points of every scatter trace, by panel.

    Args:
        figure: A pair grid.

    Returns:
        dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]]: Each
            panel's scatters as (x, y), keyed as ``_panel_traces`` keys them.
    """
    return {
        panel: [(np.asarray(trace.x), np.asarray(trace.y)) for trace in traces]
        for panel, traces in _panel_traces(figure, _SCATTER_TYPES).items()
    }


class SamplesViewTest(parameterized.TestCase):
    """The samples view shows the model's own samples.

    The check doesn't depend on the marginals' static fields, so the model is
    the fixed marginal mix and the compile caches are kept.
    """

    @FEW
    @given(
        dataset=_FIXED_MIX_DATASETS,
        family=strategies.copula_families(),
        scale=strategies.copula_plot_scales(),
        variables=_PLOTTED_VARIABLES,
        rv_params=strategies.copula_plot_sampling(),
        data=st.data(),
    )
    def test_samples_view_points_are_the_models_samples(
        self, dataset, family, scale, variables, rv_params, data
    ):
        """Each pair panel's scatter is two columns of rvs or copula_rvs."""
        labels = data.draw(
            strategies.copula_plot_labels(len(variables)), label="labels"
        )
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        figure = model.plot(
            CopulaPlotOptions.SAMPLES,
            scale=scale,
            variables=variables,
            labels=labels,
            rv_params=rv_params,
        )
        sampler = model.copula_rvs if scale is CopulaPlotScale.COPULA else model.rvs
        samples = np.asarray(sampler(rv_params))
        points = _scatter_points(figure)
        for column, row in itertools.combinations(range(len(variables)), 2):
            message = f"panel in row {row}, column {column}"
            scatters = points.get((row, column), [])
            self.assertLen(scatters, 1, msg=message)
            across, up = scatters[0]
            np.testing.assert_array_equal(
                across, samples[:, variables[column]], err_msg=f"x of the {message}"
            )
            np.testing.assert_array_equal(
                up, samples[:, variables[row]], err_msg=f"y of the {message}"
            )


class GridViewsValidityTest(parameterized.TestCase):
    """The density, cumulative and survival views plot valid functions.

    The model is the fixed marginal mix, as in SamplesViewTest: the plotted
    columns cover the boundedness types and the dataset draws the term order.
    """

    def _pair_values(self, figure, trace_type, count, shape):
        """The values each pair panel plots, with the panel named.

        Checks that every panel below the diagonal holds exactly one trace of
        the view's kind, and that its values have the view's shape.

        Args:
            figure: A pair grid.
            trace_type: The trace class the view draws in a pair panel.
            count: Number of plotted variables.
            shape: The shape of one panel's values.

        Returns:
            list[tuple[str, np.ndarray]]: Each pair panel's description and its
                float64 ``z``, indexed [along y, along x].
        """
        traces = _panel_traces(figure, trace_type)
        values = []
        for column, row in itertools.combinations(range(count), 2):
            message = f"panel in row {row}, column {column}"
            panel = traces.get((row, column), [])
            self.assertLen(panel, 1, msg=message)
            z = np.asarray(panel[0].z, dtype=np.float64)
            self.assertEqual(z.shape, shape, msg=message)
            values.append((message, z))
        return values

    @FEW
    @given(
        dataset=_FIXED_MIX_DATASETS,
        family=strategies.copula_families(),
        request=_GRID_REQUESTS,
    )
    def test_density_view_cells_are_finite_and_non_negative(
        self, dataset, family, request
    ):
        """Each pair panel's heat map holds a finite cell value of at least 0."""
        count, cells = len(request["variables"]), request["resolution"]
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        figure = model.plot(CopulaPlotOptions.PDF, **request)
        panels = self._pair_values(figure, go.Heatmap, count, (cells, cells))
        for message, density in panels:
            self.assertTrue(np.all(np.isfinite(density)), msg=message)
            self.assertGreaterEqual(density.min(), 0.0, msg=message)

    @FEW
    @given(
        dataset=_FIXED_MIX_DATASETS,
        family=strategies.copula_families(),
        request=_GRID_REQUESTS,
    )
    def test_cumulative_view_values_are_probabilities_that_do_not_decrease(
        self, dataset, family, request
    ):
        """Each pair panel's contour values lie in [0, 1] and rise on both axes."""
        count, lines = len(request["variables"]), request["resolution"] + 1
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        figure = model.plot(CopulaPlotOptions.CDF, **request)
        panels = self._pair_values(figure, go.Contour, count, (lines, lines))
        for message, cumulative in panels:
            self.assertGreaterEqual(cumulative.min(), 0.0, msg=message)
            self.assertLessEqual(cumulative.max(), 1.0, msg=message)
            for axis in _PANEL_AXES:
                # A value may fall below its neighbour by the family's accuracy
                # (1e-10 or 1e-9; see _NEIGHBOUR_TOLERANCE) and no further
                self.assertGreaterEqual(
                    np.diff(cumulative, axis=axis).min(),
                    -_NEIGHBOUR_TOLERANCE[family],
                    msg=f"along axis {axis} of the {message}",
                )

    @FEW
    @given(
        dataset=_FIXED_MIX_DATASETS,
        family=strategies.copula_families(),
        request=_GRID_REQUESTS,
    )
    def test_survival_view_values_are_probabilities_that_do_not_increase(
        self, dataset, family, request
    ):
        """Each pair panel's contour values lie in [0, 1] and fall on both axes."""
        count, lines = len(request["variables"]), request["resolution"] + 1
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        figure = model.plot(CopulaPlotOptions.SF, **request)
        panels = self._pair_values(figure, go.Contour, count, (lines, lines))
        for message, survival in panels:
            self.assertGreaterEqual(survival.min(), 0.0, msg=message)
            self.assertLessEqual(survival.max(), 1.0, msg=message)
            for axis in _PANEL_AXES:
                # A value may rise above its neighbour by the family's accuracy
                # (1e-10 or 1e-9; see _NEIGHBOUR_TOLERANCE) and no further
                self.assertLessEqual(
                    np.diff(survival, axis=axis).max(),
                    _NEIGHBOUR_TOLERANCE[family],
                    msg=f"along axis {axis} of the {message}",
                )


if __name__ == "__main__":
    absltest.main()
