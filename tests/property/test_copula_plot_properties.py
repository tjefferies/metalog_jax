# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: plots.

- the samples view's points are the model's own samples for the same sampling
  settings, bit for bit and in sampling order, on either scale.

A figure's panels are found by where their axes sit, not by trace order or axis
numbering: a trace's axes give its panel's column (the start of the x axis's
domain, left to right) and row (the start of the y axis's domain, top to
bottom). The pair panel in row r and column c, c < r, holds one scatter, of the
c-th plotted variable across and the r-th up.

The plot arguments come from ``strategies``: the scale, the plotted columns,
their labels and the sampling settings each come from a short fixed list, so
compilation stays bounded. The model is the fixed marginal mix of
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

from metalog_jax.copula.enums import CopulaPlotOptions, CopulaPlotScale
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


def _scatter_points(figure):
    """The points of every scatter trace, by panel.

    Args:
        figure: A pair grid.

    Returns:
        dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]]: Each
            panel's scatters as (x, y), keyed by (row, column) counted from the
            top left. Rows and columns are numbered over every trace's panel,
            so the diagonal's histograms count.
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
    points = {}
    for x_start, y_start, trace in starts:
        if isinstance(trace, _SCATTER_TYPES):
            panel = (rows.index(y_start), columns.index(x_start))
            points.setdefault(panel, []).append(
                (np.asarray(trace.x), np.asarray(trace.y))
            )
    return points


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


if __name__ == "__main__":
    absltest.main()
