# Copyright: Travis Jefferies 2026
"""Integration tests for the metalog copula's two families, end to end.

These tests turn eight end-to-end scenarios (all of 1 to 4 and 6 to 8, and the
empirical beta parts of 2 and 5) into automated checks of ``fit_copula``, the
fitted ``MetalogCopula`` and its conditioned scenarios,
``ConditionalMetalogCopula``:

1. **Fit and sample.** 5,000 rows of a 3-variable ``scipy.stats.multivariate_t``
   (shape correlation 0.6, 5 degrees of freedom), mapped through exp, logistic
   and identity, fit with one ``MetalogParameters`` per column. The model holds 3
   certified marginals; 10,000 ``rvs`` rows keep the data's Kendall's tau; each
   sampled column passes a KS test against its marginal.
2. **Densities and CDFs.** ``logpdf``, ``cdf`` and ``copula_cdf`` at 100 interior
   points: finite log densities, CDFs in [0, 1] and non-decreasing in every
   coordinate.
3. **Pre-fitted marginal.** Column 0's metalog fitted on 50,000 extra history
   rows and passed as its entry is kept identical, and a data value below its
   lower bound fails naming column 0.
4. **Save and reload.** Scenario 1's model reloaded by ``MetalogCopula.loads``
   from ``dumps``, and by ``MetalogCopula.load`` from a file ``save`` wrote,
   gives identical ``logpdf``, ``cdf`` and ``rvs`` (same seed). The JSON holds
   the ranks but no data value, and each marginal in the existing metalog JSON
   format. Scenario 5's conditioned scenario, reloaded the same two ways, gives
   identical ``logpdf``, ``cdf``, ``ppf`` and ``rvs``; its JSON holds the
   model, the modes, and the bounds as given with ``null`` for ±∞.
5. **Conditioning.** Scenario 1's model with column 0 ``EQUAL`` at 14, column 1
   an ``INTERVAL`` above its 0.9 quantile and column 2 ``FREE``: every sample
   satisfies the condition, ``cdf(ppf(p))`` is p for column 2 within 1e-10, and
   a second mode pattern compiles nothing new.
6. **Conditioning edges.** ``EQUAL`` on column 0's lower bound 0 fails as below
   it does, while an ``INTERVAL`` from 0 is accepted; an interval reaching below
   the support is clipped but stored as given; every mode ``FREE``, or every
   variable in (-inf, inf), gives the model's outputs; every mode ``EQUAL`` repeats
   its values with ``logpdf`` 0; an interval above column 1's 1 - 1e-12
   quantile keeps accurate quantiles, and one of probability below 1e-300
   fails; and a (4, 3) batch of conditions matches the 4 taken alone.
7. **Streams.** Scenario 1's model sampled with ``HDRPRNGParameters(trial=1)``
   twice gives identical draws. Refitted with a 4th variable, ID 400, and the
   row stream ID kept, IDs 101, 205 and 330 sample as before; refitted with
   the columns reordered, it gives the same samples with the columns
   reordered. ``jax.vmap`` of ``rvs`` over 4 seeds is the 4 seeds one at a
   time, bit for bit. A saved file edited to repeat a variable ID, or to hold
   row stream ID -1, fails to load, the second with the error ``fit_copula`` gives for
   ``row_stream_id=-1``. Only the public API is used, and it takes no
   uniforms, so "the same uniforms give the same samples" is checked where the
   uniforms are known to agree: a scenario with every variable ``EQUAL`` draws
   none, and samples identically from HDR and from jax.random.
   tests/unit/copula/test_sampling.py replays one generator's uniforms into
   the other.
8. **Batching and compilation.** 8 datasets of 1,000 rows of scenario 1's kind
   fitted in one ``fit_copula`` call on (8, 1000, 3) data, for both families.
   Each slice has the ranks, or the correlation and nu, of that dataset fitted
   alone, bit for bit, and marginal coefficients within 1e-7 of the largest.
   A batch of 1,010 rows fitted after it compiles nothing but steps that take
   an array of 1,010 rows (``jax.log_compiles``), each column's marginal
   quantile step among them. One NaN, or one constant column, in one dataset
   fails the whole batch with the error that dataset gives alone. ``condition``
   on the batched model takes one (3,) condition for all 8 fits, or an (8, 3)
   array of one per fit, and each slice matches that fit conditioned alone;
   the Student-t conditions are ``EQUAL`` ones, as in scenario 5.

A cross-product covers the four boundedness types, the three fit methods and
both term orders at d = 2: each sampled column lies inside its marginal's
support and passes a KS test against it. Each boundedness type maps the
multivariate t data into its support, as tests/integration/test_metalog_ks.py
fits each boundedness type to a distribution on its support. Scenario 5's mixed
condition runs on each boundedness type in turn, with every column of that
type, so the type is both conditioned and queried; the scenario's ``ppf``,
``cdf`` and ``logpdf`` are held to the NumPy reference of
tests/unit/copula/reference.py within the copula's tolerances, and its samples
satisfy the condition.

The empirical beta copula's margins are exactly uniform for tie-free data, and
every column here is continuous, so each sampled column follows its marginal
exactly and the KS null hypothesis holds. Every seed is fixed.

The Student-t family (``family=CopulaFamily.STUDENT_T``, nu by profile
likelihood) has its own parts:

- **Scenario 2, densities.** Scenario 1's data fitted with the t family:
  ``logpdf`` finite and ``pdf`` positive at the 100 interior points, and
  ``logpdf`` and ``copula_logpdf`` within an absolute 1e-8 of
  ``scipy.stats.multivariate_t`` over its t marginals. ``cdf`` and
  ``copula_cdf`` lie in [0, 1] and don't decrease as a coordinate grows (within
  the integration's 2e-4); ``cdf_with_error`` estimates at most 1e-4 and its
  probabilities are ``cdf``'s bits; a point alone gives its batch value; and a
  25-variable model, past the 1e-4 promise, gives a repeatable ``cdf`` in
  [0, 1] with an error estimate.
- **Scenario 4.** The t model and an ``EQUAL`` scenario on it, reloaded both
  ways, give identical outputs (the scenario's per-variable ``cdf`` included,
  the model's joint ``cdf`` left out); the model's parameters hold exactly
  ``correlation``, ``df``, ``df_method`` and ``projected``.
- **Scenario 5.** Scenario 5's mixed condition fails on the t model with the
  ``INTERVAL`` error that points to the empirical beta family; column 0
  ``EQUAL`` at 14 gives samples that repeat it and ``cdf(ppf(p)) = p`` for the
  free columns; a second ``EQUAL`` pattern compiles nothing new.
- **Scenario 7.** The t sampler's first variable returns its own uniform on the
  copula scale, so a model fitted with each ID first in turn shows each ID
  drawing the public ``hdrprng`` stream of that ID at trials 1 + i, whatever
  the column order and with ID 400 added; the samples aren't compared across
  orders, because they may differ. A scenario with ID 101 ``EQUAL`` at 14 gives
  back the stream of its first free variable through its conditional ``cdf``,
  in every order. Repeated draws, the seed batch, the repeated variable ID and
  the every-``EQUAL`` scenario are checked as for the empirical beta family.
- **The coverage matrix.** Every boundedness type, fit method and term order, at
  d = 2 and 4, on data with no, +0.8 and -0.6 dependence: the correlation is
  sin(pi tau_b / 2) of the data and nu a grid value, samples lie inside the
  support, each sampled column passes KS against its marginal, each pair's
  sample tau is (2/pi) arcsin rho, and ``logpdf`` matches scipy. A t copula with
  rho = 0 isn't the independence copula (its tails stay dependent), so
  "independent" names the data, and nothing asserts independent outputs.
- **Conditioning on each boundedness type.** Column 0 ``EQUAL`` at its 0.75
  quantile and columns 1 and 2 ``FREE``, every column of one type, so the type
  is conditioned and queried at once: ``ppf``, ``cdf`` and ``logpdf`` against
  the index-sliced NumPy reference of tests/unit/copula/reference.py, mapped to
  each variable's scale through its marginal.

The t copula's margins are exactly uniform too, so its KS tests share the
module's Bonferroni split. The ``metalog_jax.copula.student_t`` module is
imported when a test runs, so the empirical beta tests collect and run while it
is missing.

Four more scenarios cover the samples view of ``plot``, each for both
families. They carry on the numbering:

9. **One call.** ``model.plot(CopulaPlotOptions.SAMPLES)`` on scenario 1's
   model shows the figure once and returns it: 3 diagonal panels, each with a
   histogram of that variable's samples scaled as a density and one curve, and
   3 pair panels below the diagonal. The points are ``model.rvs`` with seed 0
   and size 2,000, column for column, bit for bit, and a second call returns a
   figure with an equal ``to_dict()``.
10. **Copula scale and HDR.** The same with ``scale=CopulaPlotScale.COPULA``,
    and on both scales with ``HDRPRNGParameters(trial=1)``: the points are
    ``model.copula_rvs`` (``model.rvs`` on the variables' own scales) for the
    same settings, bit for bit, and on the copula scale every point lies in
    the unit square.
11. **Selection and the limit.** A 12-variable model: the samples view of all
    12 fails with a ``ValueError`` that states the limit of 8, how to choose
    variables and the dependence view, and displays nothing. With
    ``variables=[0, 3, 7]`` it shows those columns in that order, each axis
    labelled in the form ``column 3 (ID 1021)``.
12. **No display.** A plain ``python`` process that sets
    ``plotly.io.renderers.default = None`` itself, fits a small model and plots
    its samples gets the figure back. The test process has that renderer from
    the repository's conftest.py, which a child process doesn't inherit.

Three more cover the density, cumulative, survival and dependence views of a
joint model, each for both families:

13. **The same call as a single metalog's.** A function that calls
    ``plot(MetalogPlotOptions.CDF)`` on whatever it is given returns a Plotly
    figure for a marginal and, unchanged, for the model: figures of one type,
    the model's shown once and equal to the one ``CopulaPlotOptions.CDF``
    gives. The same holds for ``PDF`` and ``SF``. On the variables' own
    scales each diagonal panel holds the curve a single metalog's plot draws,
    across the window: the marginal's own quantiles at 201 probabilities from
    0.001 to 0.999, against its density, the probability, or one minus it,
    bit for bit. The same function, unchanged, returns a figure of the same
    type for a conditioned scenario too, shown once and equal to the one the
    scenario's ``plot`` gives for the view of the same name.
14. **Exact views.** ``plot(PDF)``, ``plot(CDF)`` and ``plot(SF)`` on scenario
    1's model, on both scales. Each pair panel holds one heat map (density)
    or one contour trace (cumulative, survival) on the grid lines: the
    probabilities 0.001 + g * 0.998 / 32, or each marginal's quantiles of
    them. A density panel's cell values times the cells' areas sum to the
    pair's probability of the window within 1e-6, and each is within 1e-8 of
    the reference's cell. Cumulative and survival panels match an independent
    reference within 1e-10 (empirical beta: ``scipy.special.betainc`` row by
    row) or 1e-9 (Student-t: ``scipy.integrate.dblquad`` of the pair density,
    and the Dunnett-Sobel closed form, which the fitted nu = 5 allows), and
    cumulative panels match ``model.cdf`` with the third coordinate above its
    support within 1e-10 or, for the Student-t family, the 1e-4 of that
    function. Every plotted value is valid, nothing is drawn below 0 for the
    variable bounded below by 0 or outside [0, 1] for the one bounded there,
    ``resolution=64`` gives 64 cells along each axis and ``resolution=4``
    fails with a ``ValueError``.
15. **Dependence.** ``plot(DEPENDENCE)`` on the 12-variable model is one 12 by
    12 symmetric matrix with a unit diagonal. Student-t cells are (2/pi)
    arcsin of the stored correlation, and empirical beta cells are
    ``scipy.stats.kendalltau`` on the data's columns, both within 1e-12; only
    the empirical beta title says the values are the fitted data's rank
    correlation. The title names no scale, and the copula scale gives a
    figure with an equal ``to_dict()``.

Three more cover the views of a conditioned scenario of scenario 1's model:

16. **A scenario.** Scenario 5's mixed condition on the empirical beta model
    (column 0 ``EQUAL`` at 14, column 1 an ``INTERVAL`` above its 0.9
    quantile, column 2 ``FREE``), then ``plot(PDF)``, ``plot(CDF)`` and
    ``plot(SF)``: one panel per variable, each with its marginal's curve.
    Column 0 shows a mark at 14 and no conditional curve, column 1 a
    conditional curve above the 0.9 quantile and a mark there, and column 2 a
    conditional curve, told apart from the marginal's by its legend entry and
    dash style. Each conditional curve runs along ``scenario.ppf`` across the
    window; ``scenario.cdf`` at the plotted values is the plotted probability
    (or one minus it) within 1e-10, and the plotted density is within a
    relative 1e-6 of the reference density of tests/unit/copula/reference.py
    and of the slope of ``scenario.cdf`` by central differences. ``plot(SAMPLES)`` shows
    columns 1 and 2 only, ``scenario.rvs`` bit for bit, each diagonal curve
    the conditional density, and ``column 0 (ID 101) = 14`` in its title.
    ``plot(CDF, scale=CopulaPlotScale.COPULA)`` and ``plot(DEPENDENCE)`` fail
    with a ``ValueError`` and display nothing.
17. **A batch of scenarios.** The same condition with column 0 at 12, 14 and
    16 at once, (3, 3) arrays: each panel has one marginal curve and each
    scenario's curve or marks, named by ``scenario_labels`` or by default
    ``scenario 0``, ``scenario 1`` and ``scenario 2``, and each scenario's
    lines are those it draws alone, bit for bit. ``plot(SAMPLES)`` on the
    batch fails saying to plot one scenario, and a batch of 9 fails naming
    the limit of 8.
18. **A Student-t scenario.** Column 0 ``EQUAL`` at 14 and columns 1 and 2
    ``FREE`` on the Student-t model, the family's conditions being ``EQUAL``
    ones, and every check of 16 and 17 on it.

A scenario in which every variable is ``EQUAL`` draws each marginal's curve
with a mark at its value for ``PDF``, ``CDF`` and ``SF``, and its samples view
fails saying every variable is fixed.

Two more cover the model check and the calls every plot rejects, each for
both families:

19. **Model check.** ``plot(SAMPLES, data=data)`` on scenario 1's model with
    its 5,000 rows, on both scales: every pair panel draws two series of
    points, the samples and then the data, each named once in the legend
    and with its own marker symbol. On the variables' own scales the data
    series is the data as given, bit for bit, and on the copula scale it is
    ``scipy.stats.rankdata(data, axis=0) / (n + 1)`` within 1e-15. Data with
    2 columns, with a NaN or with no rows fails with a ``ValueError`` and
    displays nothing; one row is drawn, at 0.5 on the copula scale. No
    number in the JSON of a figure drawn without the data is a data value,
    while the figure drawn with them holds every one.
20. **Rejections.** ``plot("pdf")``, ``plot(7)``, ``plot(2)``,
    ``plot(SAMPLES, resolution=32)``, ``plot(PDF, rv_params=...)`` and
    ``plot(DEPENDENCE, variables=[0])`` on the model,
    ``plot(CDF, resolution=32)`` and ``plot(CDF, scenario_labels=["a"])`` on a
    single scenario, a plot of a model fitted to a (4, 1000, 3) batch, and
    ``plot(PDF)`` inside ``jax.jit`` each fail with a ``ValueError`` naming
    the problem and display nothing. A model with a marginal that has no
    coefficients fails with ``NotFittedError``.

A panel is found in a figure by where its axes sit: the columns are the
horizontal axes' domains from left to right and the rows the vertical axes'
domains from top to bottom, so panel (r, c) is the one in row r and column c.
A pair panel's points are its one ``Scatter`` or ``Scattergl`` trace, or with
data its two: the samples' and then the data's. In the
exact views a pair panel's one trace has the column variable's grid lines as
``x``, the row variable's as ``y``, and ``z[a][b]`` the value at ``y[a]`` and
``x[b]``; a heat map's ``z`` holds one value per cell between the lines.
"""

import base64
import collections
import contextlib
import functools
import importlib
import itertools
import json
import logging
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import NamedTuple
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from absl.testing import absltest, parameterized
from jax.experimental import checkify
from scipy import special, stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogPlotOptions,
    MetalogRandomVariableParameters,
)
from metalog_jax.copula import base as copula_base
from metalog_jax.copula.base import MetalogCopula
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
    DegreesOfFreedomMethod,
    _DfGrid,
    _PlotCurve,
    _PlotPairGrid,
    _PlotResolution,
    _PlotSampling,
    _PlotScenarios,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import TermOrder, get_engine, is_feasible
from metalog_jax.metalog import fit
from metalog_jax.utils import (
    DEFAULT_Y,
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
    NotFittedError,
    hdrprng,
)
from tests.unit.copula import reference

_DATA_SEED = 20261211
_CROSS_PRODUCT_DATA_SEED = 20261212
_SAMPLE_SEED = 7
_POINTS_SEED = 11

# The multivariate t of scenario 1
_SHAPE_CORRELATION = 0.6
_DEGREES_OF_FREEDOM = 5

_IDS = (101, 205, 330)
_NUM_ROWS = 5_000
_NUM_HISTORY_ROWS = 50_000
_NUM_DRAWS = 10_000
_NUM_POINTS = 100

# Seven terms, so the two term orders span different functions (they agree for
# up to 6 terms; see MetalogParameters.term_order).
_NUM_TERMS = 7

# The cross-product fits 2 columns of 1,000 rows and draws 2,000 rows per case:
# enough for a KS test to catch a wrong marginal or a wrong copula margin, and
# small enough that the 24 cases stay cheap.
_CROSS_PRODUCT_IDS = (3, 8)
_CROSS_PRODUCT_NUM_ROWS = 1_000
_CROSS_PRODUCT_NUM_DRAWS = 2_000

# Interior points sit on the copula scale in [0.05, 0.95], away from the
# marginals' tails. A coordinate stepped up by 0.02 stays inside (0, 1).
_INTERIOR_LOW = 0.05
_INTERIOR_HIGH = 0.95
_PROBABILITY_STEP = 0.02

# Sampling error at fixed seeds: tau within 0.03 at 5,000 rows and 10,000 draws
_TAU_TOLERANCE = 0.03

# The family-wise false-failure rate of this module's KS tests, split evenly
# across the tests by Bonferroni. Each column follows its marginal exactly, so a
# correct implementation fails one of them with probability at most 0.001, the
# significance level tests/integration/test_metalog_ks.py uses.
_KS_FAMILY_ALPHA = 1e-3

# The empirical beta cdf and copula_cdf are within an absolute 1e-10 of their
# reference, so a decrease smaller than that as a coordinate grows is rounding,
# not a decreasing CDF.
_CDF_MONOTONE_ATOL = 1e-10

_FREE = ConditionMode.FREE.value
_EQUAL = ConditionMode.EQUAL.value
_INTERVAL = ConditionMode.INTERVAL.value

# Scenario 5: column 0 EQUAL at 14, column 1 an INTERVAL above its
# marginal's 0.9 quantile (q90), column 2 FREE.
_SCENARIO_EQUAL_VALUE = 14.0
_INTERVAL_LEVEL = 0.9
_FREE_COLUMN = 2

# The boundedness cases condition column 0 at its marginal's 0.75 quantile, as
# scenario 5's 14 is a fixed value inside column 0's upper tail. They fit 1,000
# rows of 3 columns per type: enough rows for the reference to differ from the
# marginals, and few enough for its one scipy call per row.
_EQUAL_LEVEL = 0.75
_CONDITIONING_DATA_SEED = 20261213
_CONDITIONING_NUM_ROWS = 1_000

# The range of p the conditional ppf's accuracy covers, 0.001 to 0.999, with
# 0.9 for scenario 5's cdf(ppf(p)) check; interior probabilities whose
# reference quantiles lie inside the conditioned support; and marginal levels
# that fall below, inside and above column 1's interval.
_PROBABILITIES = np.array([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
_INTERIOR_PROBABILITIES = np.array([0.05, 0.3, 0.6, 0.95])
_GRID_LEVELS = np.array([0.02, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 0.98])

# Conditions given as marginal levels: one (mode, lower level, upper level) per
# column, level 0 meaning -inf and level 1 +inf. The second pattern puts every
# mode on a different column from scenario 5's; the batch adds it, a third
# pattern and every mode FREE to scenario 5's condition.
_SECOND_PATTERN = ((_FREE, 0.0, 1.0), (_EQUAL, 0.5, 1.0), (_INTERVAL, 0.0, 0.5))
_BATCH_CONDITIONS = (
    _SECOND_PATTERN,
    ((_INTERVAL, 0.1, 0.6), (_FREE, 0.0, 1.0), (_EQUAL, 0.3, 1.0)),
    ((_FREE, 0.0, 1.0),) * 3,
)

# Scenario 6: an interval starting below column 0's bound 0, and
# its upper end
_BELOW_SUPPORT = -0.2
_INTERVAL_TOP = 5.0
# The far-tail interval lies above column 1's 1 - 1e-12 quantile; at
# p = 1 - 1e-6 its ppf is only promised valid.
_FAR_TAIL_PROBABILITY = 1e-12
_EXTREME_PROBABILITY = 1.0 - 1e-6
# A copula-scale logit whose upper tail has probability e^-400, about 1e-174
_TAIL_LOGIT = 400.0

# The empirical beta conditionals' tolerances: ppf a relative 1e-8 for p from
# 0.001 to 0.999, cdf an absolute 1e-10, and logpdf an absolute 1e-8 on the log
# density. A scenario with every mode FREE, or whole-line intervals, is held to
# the same values against the model, and so is a Student-t EQUAL conditional
# against its index-sliced reference.
_CONDITIONAL_PPF_RTOL = 1e-8
_CONDITIONAL_CDF_ATOL = 1e-10
_CONDITIONAL_LOGPDF_ATOL = 1e-8


def _support_params(boundedness, method, term_order):
    """Return the marginal settings whose support holds _TO_SUPPORT's data.

    Args:
        boundedness: The marginal's boundedness type.
        method: The marginal's fit method.
        term_order: The marginal's term order.

    Returns:
        MetalogParameters: Lower bound 0 and, for BOUNDED, upper bound 1;
            STRICTLY_UPPER_BOUND's upper bound is 0.
    """
    upper_bound = 1.0 if boundedness == MetalogBoundedness.BOUNDED else 0.0
    return MetalogParameters(
        boundedness=boundedness,
        method=method,
        lower_bound=0.0,
        upper_bound=upper_bound,
        num_terms=_NUM_TERMS,
        term_order=term_order,
    )


# Increasing maps from the real line into each boundedness type's support, as
# _support_params sets it: identity, exp onto (0, inf), z -> -exp(-z) onto
# (-inf, 0), and the logistic function onto (0, 1).
_TO_SUPPORT = {
    MetalogBoundedness.UNBOUNDED: lambda z: z,
    MetalogBoundedness.STRICTLY_LOWER_BOUND: np.exp,
    MetalogBoundedness.STRICTLY_UPPER_BOUND: lambda z: -np.exp(-z),
    MetalogBoundedness.BOUNDED: special.expit,
}

# Scenario 1's columns: exp, logistic and identity
_SCENARIO_BOUNDEDNESS = (
    MetalogBoundedness.STRICTLY_LOWER_BOUND,
    MetalogBoundedness.BOUNDED,
    MetalogBoundedness.UNBOUNDED,
)
_SCENARIO_ENTRIES = [
    _support_params(boundedness, MetalogFitMethod.Feasible, TermOrder.METALOG_2)
    for boundedness in _SCENARIO_BOUNDEDNESS
]

_CROSS_PRODUCT = tuple(
    itertools.product(MetalogBoundedness, MetalogFitMethod, TermOrder)
)
_CROSS_PRODUCT_CASES = tuple(
    (
        f"{boundedness.name.lower()}_{method.name.lower()}_{order.name.lower()}",
        boundedness,
        method,
        order,
    )
    for boundedness, method, order in _CROSS_PRODUCT
)

# One KS test per sampled column: scenario 1's columns and the cross-product's
_BOUNDEDNESS_CASES = tuple(
    (boundedness.name.lower(), boundedness) for boundedness in MetalogBoundedness
)

# The Student-t coverage matrix: the cross-product above at d = 2 and 4, on data
# drawn with every pair independent, every pair at +0.8, or neighbouring columns
# at -0.6 and columns two apart at +0.6 (an equicorrelation of -0.6 isn't
# positive definite at d = 4). Its sizes are the cross-product's: 1,000 rows and
# 2,000 draws per case. A case of d columns takes the first d _STUDENT_T_IDS.
_STUDENT_T = CopulaFamily.STUDENT_T
_STUDENT_T_DATA_SEED = 20261214
_STUDENT_T_IDS = (3, 8, 13, 21)
_STUDENT_T_DIMS = (2, 4)
_STUDENT_T_DEPENDENCE = (("independent", 0.0), ("positive", 0.8), ("negative", -0.6))
_STUDENT_T_MATRIX = tuple(
    itertools.product(_CROSS_PRODUCT, _STUDENT_T_DIMS, _STUDENT_T_DEPENDENCE)
)
_STUDENT_T_CASES = tuple(
    (
        f"{name}_d{dim}_{dependence_name}",
        boundedness,
        method,
        order,
        dim,
        dependence,
    )
    for ((name, boundedness, method, order), dim, (dependence_name, dependence)) in (
        itertools.product(_CROSS_PRODUCT_CASES, _STUDENT_T_DIMS, _STUDENT_T_DEPENDENCE)
    )
)
_STUDENT_T_NUM_POINTS = 20

# rho = sin(pi tau_b / 2) from the exact tau-b: the library's tau-b and scipy's
# are ratios of the same pair counts, and one sine adds an ulp, so 1e-14 allows
# rounding and nothing more (as tests/unit/copula/test_student_t.py argues).
_RHO_ATOL = 1e-14

# The sample tau of a pair against the t copula's closed form (2/pi) arcsin rho.
# At 2,000 draws tau's standard error is at most sqrt(4 / (9 * 2,000)) = 0.015.
# The matrix compares 72 pairs at d = 2 and 432 at d = 4; a Bonferroni split of
# a 1e-3 family-wise rate over 504 comparisons is 4.8 standard errors, 0.072.
_STUDENT_T_TAU_TOLERANCE = 0.075

# The Student-t copula_logpdf and logpdf: an absolute 1e-8 on the log density
# against scipy.stats.multivariate_t with t marginals.
_STUDENT_T_LOGPDF_ATOL = 1e-8

# The t cdf is integrated numerically within an absolute 1e-4 for 2 <= d <= 20,
# and cdf_with_error's estimate is held to the same bound.
_STUDENT_T_CDF_ERROR = 1e-4
# Two t cdf values each within 1e-4 of the truth can be out of order by up to
# 2e-4, so a decrease smaller than that as a coordinate grows is integration
# error, not a decreasing CDF.
_STUDENT_T_CDF_MONOTONE_ATOL = 2 * _STUDENT_T_CDF_ERROR
# Above d = 20 the 1e-4 isn't promised; 25 variables check what is.
_STUDENT_T_WIDE_DIM = 25
_STUDENT_T_WIDE_ROWS = 500

# Scenario 7. HDR draws start at trial 1, with the entity, time
# and agent coordinates at their defaults. Each comparison is bit-for-bit or
# against a stream, where a wrong stream moves every draw, so 1,000 draws, and
# 64 per seed of the batch, are enough.
_HDR_FIRST_TRIAL = 1
_STREAM_NUM_DRAWS = 1_000
_BATCH_SEEDS = (3, 8, 21, 34)
_BATCH_NUM_DRAWS = 64
# The refit's 4th variable: ID 400, the identity column plus seeded standard
# normal noise, so it depends on the other three.
_ADDED_ID = 400
_ADDED_COLUMN_SEED = 20261215
_ADDED_ENTRY = _support_params(
    MetalogBoundedness.UNBOUNDED, MetalogFitMethod.Feasible, TermOrder.METALOG_2
)
# Column orders of the refits, as indices into scenario 1's columns. The two
# rotations put IDs 205 and 330 first, where a Student-t model shows a
# variable's stream (see StudentTStreamsScenarioTest).
_AS_FITTED = (0, 1, 2)
_REORDERINGS = (("id_205_first", (1, 2, 0)), ("id_330_first", (2, 0, 1)))
_ORDERS = (("as_fitted", _AS_FITTED), *_REORDERINGS)
_SAMPLERS = (("rvs", "rvs"), ("copula_rvs", "copula_rvs"))
_REORDERED_SAMPLERS = tuple(
    (f"{name}_{method}", order, method)
    for name, order in _REORDERINGS
    for method, _ in _SAMPLERS
)
# A stream read back from a Student-t model's samples went through a t quantile
# and a t CDF, and for a conditioned scenario through the marginal's quantile
# and the conditional CDF too. The round trip returns the uniform within an
# absolute 1e-10, the tolerance of the conditional cdf; the stream of another
# ID differs by about 1/3 on average.
_STREAM_ATOL = 1e-10

# Scenario 8: 8 datasets of 1,000 rows of scenario 1's kind, and
# 8 more of 1,010 rows, a row count in the same power-of-two band (513 to 1,024
# rows pad to 1,024). One dataset of a batch is the one made to fail; 0.25 is
# inside column 1's support (0, 1), so only its being constant is wrong.
_FAMILIES = (
    ("empirical_beta", CopulaFamily.EMPIRICAL_BETA),
    ("student_t", _STUDENT_T),
)
_DATASETS_SEED = 20261216
_SAME_BAND_DATASETS_SEED = 20261217
_NUM_DATASETS = 8
_DATASET_NUM_ROWS = 1_000
_SAME_BAND_NUM_ROWS = 1_010
_FAILING_DATASET = 5
_NAN_ROW = 17
_CONSTANT_COLUMN = 1
_CONSTANT_VALUE = 0.25
# The leaves scenario 8 names for each family: the ranks, or rho and nu. A
# batched fit gives them bit for bit (sorts, integer counts and an argmax).
_COPULA_PARAMETERS = {
    CopulaFamily.EMPIRICAL_BETA: ("ranks",),
    _STUDENT_T: ("correlation", "df"),
}
# Marginal coefficients of a batched fit agree with the single fit to within
# 1e-7 of the largest coefficient: the existing Feasible solver's tolerance
# across batch sizes.
_COEFFICIENT_RELATIVE_TOLERANCE = 1e-7
# One condition per fit, as marginal levels of that fit, the patterns taken in
# turn: scenario 5's and two more for the empirical beta family, and two EQUAL
# patterns for the Student-t family, which takes no INTERVAL.
_UNCONDITIONED = (_FREE, 0.0, 1.0)
_PER_FIT_PATTERNS = {
    CopulaFamily.EMPIRICAL_BETA: (
        (
            (_EQUAL, _EQUAL_LEVEL, 1.0),
            (_INTERVAL, _INTERVAL_LEVEL, 1.0),
            _UNCONDITIONED,
        ),
        _SECOND_PATTERN,
        ((_INTERVAL, 0.1, 0.6), _UNCONDITIONED, (_EQUAL, 0.3, 1.0)),
    ),
    _STUDENT_T: (
        ((_EQUAL, _EQUAL_LEVEL, 1.0), _UNCONDITIONED, _UNCONDITIONED),
        (_UNCONDITIONED, (_EQUAL, 0.5, 1.0), (_EQUAL, 0.3, 1.0)),
    ),
}
_CONDITION_SHAPES = tuple(
    (f"{family_name}_{shape_name}", family, per_fit)
    for family_name, family in _FAMILIES
    for shape_name, per_fit in (
        ("one_condition_for_all", False),
        ("one_condition_per_fit", True),
    )
)
_COMPILE_MESSAGE = "Compiling "
_QUANTILE_STEP = re.compile(r"\bquantile\b")

_NUM_KS_TESTS = (
    len(_IDS)
    + len(_CROSS_PRODUCT) * len(_CROSS_PRODUCT_IDS)
    + sum(dim for _, dim, _ in _STUDENT_T_MATRIX)
)
_KS_ALPHA = _KS_FAMILY_ALPHA / _NUM_KS_TESTS


def _multivariate_t_rows(seed, num_rows, dim):
    """Draw rows of the scenario's multivariate t, on the real line.

    Args:
        seed: The NumPy generator seed.
        num_rows: The number of rows.
        dim: The number of columns.

    Returns:
        np.ndarray: A (num_rows, dim) sample with equal pairwise shape
            correlation _SHAPE_CORRELATION and _DEGREES_OF_FREEDOM.
    """
    shape = np.full((dim, dim), _SHAPE_CORRELATION)
    np.fill_diagonal(shape, 1.0)
    distribution = stats.multivariate_t(
        loc=np.zeros(dim),
        shape=shape,
        df=_DEGREES_OF_FREEDOM,
        seed=np.random.default_rng(seed),
    )
    return distribution.rvs(size=num_rows)


def _map_columns(rows, boundedness_types):
    """Map each column into its boundedness type's support.

    Args:
        rows: A (n, d) sample on the real line.
        boundedness_types: One boundedness type per column.

    Returns:
        np.ndarray: The (n, d) mapped sample.
    """
    return np.column_stack(
        [
            _TO_SUPPORT[boundedness](rows[:, j])
            for j, boundedness in enumerate(boundedness_types)
        ]
    )


@functools.cache
def _scenario_data():
    """Draw scenario 1's data once.

    Returns:
        np.ndarray: The (5,000, 3) mapped data.
    """
    rows = _multivariate_t_rows(_DATA_SEED, _NUM_ROWS, len(_IDS))
    return _map_columns(rows, _SCENARIO_BOUNDEDNESS)


@functools.cache
def _scenario_fit():
    """Fit scenario 1's data once, for every test that uses it.

    Returns:
        tuple: The (5,000, 3) mapped data and the fitted model.
    """
    data = _scenario_data()
    return data, fit_copula(data, _SCENARIO_ENTRIES, list(_IDS))


@functools.cache
def _student_t_scenario_fit():
    """Fit scenario 1's data with the Student-t family once, nu by profile likelihood.

    Returns:
        tuple: The (5,000, 3) mapped data and the fitted Student-t model.
    """
    data = _scenario_data()
    return data, fit_copula(data, _SCENARIO_ENTRIES, list(_IDS), family=_STUDENT_T)


def _student_t():
    """Return the Student-t module, imported when a test runs.

    Returns:
        module: ``metalog_jax.copula.student_t``.
    """
    return importlib.import_module("metalog_jax.copula.student_t")


def _assert_settings_match(test_case, marginal, entry):
    """Assert a fitted marginal carries the static settings of its entry.

    Args:
        test_case: The running test case.
        marginal: The fitted metalog.
        entry: The MetalogParameters it was fitted with.
    """
    params = marginal.metalog_params
    for name in ("boundedness", "method", "num_terms", "term_order"):
        test_case.assertEqual(getattr(params, name), getattr(entry, name), name)


def _rv_params(size):
    """Return jax.random sampling parameters with the module's sample seed.

    Args:
        size: The number of draws.

    Returns:
        MetalogRandomVariableParameters: The sampling parameters.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(_SAMPLE_SEED), size=size
    )


def _ks_pvalue(samples, marginal):
    """Return the KS p-value of samples against a marginal's CDF.

    Args:
        samples: One sampled column, shape (size,).
        marginal: The fitted metalog the column should follow.

    Returns:
        float: The two-sided one-sample KS p-value.
    """
    return stats.kstest(
        samples, lambda x: np.asarray(marginal.cdf(jnp.asarray(x)))
    ).pvalue


def _assert_trees_identical(actual, expected):
    """Assert two pytrees share structure and static fields, and every leaf.

    Args:
        actual: The pytree under test.
        expected: The reference pytree.
    """
    np.testing.assert_equal(
        jax.tree_util.tree_structure(actual), jax.tree_util.tree_structure(expected)
    )
    expected_leaves = jax.tree_util.tree_leaves(expected)
    actual_leaves = jax.tree_util.tree_leaves_with_path(actual)
    for (path, actual_leaf), expected_leaf in zip(
        actual_leaves, expected_leaves, strict=True
    ):
        np.testing.assert_array_equal(
            actual_leaf, expected_leaf, err_msg=jax.tree_util.keystr(path)
        )


class FitAndSampleScenarioTest(parameterized.TestCase):
    """Scenario 1: fit 3 mapped t columns, then sample."""

    @classmethod
    def setUpClass(cls):
        """Fit the scenario's data once and draw 10,000 joint rows."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.samples = np.asarray(cls.model.rvs(_rv_params(_NUM_DRAWS)))

    def test_model_holds_three_certified_marginals(self):
        """Each column has a marginal with its settings that passes the certificate."""
        self.assertLen(self.model.marginals, len(_IDS))
        for marginal, entry in zip(
            self.model.marginals, _SCENARIO_ENTRIES, strict=True
        ):
            _assert_settings_match(self, marginal, entry)
            engine = get_engine(marginal.num_terms, marginal.term_order)
            self.assertTrue(bool(is_feasible(engine, marginal.a)))

    def test_rvs_returns_one_row_per_draw(self):
        """Sampling returns a (size, d) array of finite values."""
        self.assertEqual(self.samples.shape, (_NUM_DRAWS, len(_IDS)))
        self.assertTrue(np.all(np.isfinite(self.samples)))

    @parameterized.named_parameters(
        ("exp_and_logistic", 0, 1),
        ("exp_and_identity", 0, 2),
        ("logistic_and_identity", 1, 2),
    )
    def test_samples_keep_the_data_kendall_tau(self, first, second):
        """Each pair's sample tau is within sampling error of the data's tau."""
        data_tau = stats.kendalltau(self.data[:, first], self.data[:, second])
        sample_tau = stats.kendalltau(self.samples[:, first], self.samples[:, second])
        np.testing.assert_allclose(
            sample_tau.statistic, data_tau.statistic, rtol=0, atol=_TAU_TOLERANCE
        )

    @parameterized.named_parameters(
        ("exp", 0),
        ("logistic", 1),
        ("identity", 2),
    )
    def test_each_sampled_column_follows_its_marginal(self, column):
        """A KS test doesn't reject the sampled column against its marginal."""
        pvalue = _ks_pvalue(self.samples[:, column], self.model.marginals[column])
        self.assertGreater(pvalue, _KS_ALPHA)


class DensityAndCdfScenarioTest(parameterized.TestCase):
    """Scenario 2, empirical beta: densities and CDFs inside."""

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's model and place 100 interior points.

        The points are uniform on [0.05, 0.95]^3 on the copula scale, mapped to
        each variable's scale by its marginal's ppf.
        """
        super().setUpClass()
        _, cls.model = _scenario_fit()
        rng = np.random.default_rng(_POINTS_SEED)
        cls.uniforms = rng.uniform(
            _INTERIOR_LOW, _INTERIOR_HIGH, size=(_NUM_POINTS, len(_IDS))
        )
        cls.points = _to_variable_scale(cls.model, cls.uniforms)

    def _stepped_uniforms(self, column):
        """Return the interior points with one coordinate stepped up.

        Args:
            column: The coordinate to step up by _PROBABILITY_STEP.

        Returns:
            np.ndarray: A copy of the copula-scale points.
        """
        stepped = self.uniforms.copy()
        stepped[:, column] += _PROBABILITY_STEP
        return stepped

    def test_log_density_is_finite_and_density_positive(self):
        """The log density is finite and the density positive at interior points."""
        logpdf = np.asarray(self.model.logpdf(self.points))
        pdf = np.asarray(self.model.pdf(self.points))
        self.assertEqual(logpdf.shape, (_NUM_POINTS,))
        self.assertTrue(np.all(np.isfinite(logpdf)))
        self.assertTrue(np.all(pdf > 0.0))

    @parameterized.named_parameters(("cdf", "cdf"), ("copula_cdf", "copula_cdf"))
    def test_cdf_lies_in_the_unit_interval(self, method):
        """The joint and copula CDFs are in [0, 1] at every interior point."""
        points = self.uniforms if method == "copula_cdf" else self.points
        values = np.asarray(getattr(self.model, method)(points))
        self.assertEqual(values.shape, (_NUM_POINTS,))
        self.assertTrue(np.all((values >= 0.0) & (values <= 1.0)))

    @parameterized.named_parameters(
        ("exp", 0),
        ("logistic", 1),
        ("identity", 2),
    )
    def test_cdf_does_not_decrease_as_a_coordinate_grows(self, column):
        """Stepping one coordinate up never lowers the joint cdf."""
        stepped = _to_variable_scale(self.model, self._stepped_uniforms(column))
        before = np.asarray(self.model.cdf(self.points))
        after = np.asarray(self.model.cdf(stepped))
        self.assertTrue(np.all(after >= before - _CDF_MONOTONE_ATOL))

    @parameterized.named_parameters(
        ("exp", 0),
        ("logistic", 1),
        ("identity", 2),
    )
    def test_copula_cdf_does_not_decrease_as_a_coordinate_grows(self, column):
        """Stepping one uniform up never lowers copula_cdf."""
        before = np.asarray(self.model.copula_cdf(self.uniforms))
        after = np.asarray(self.model.copula_cdf(self._stepped_uniforms(column)))
        self.assertTrue(np.all(after >= before - _CDF_MONOTONE_ATOL))


class PrefittedMarginalScenarioTest(parameterized.TestCase):
    """Scenario 3: column 0's metalog fitted on a long history."""

    @classmethod
    def setUpClass(cls):
        """Draw the data and a 50,000-row history, and fit column 0's history.

        The history comes from the same multivariate t as the data, after the
        data's rows, and is mapped the same way.
        """
        super().setUpClass()
        rows = _multivariate_t_rows(
            _DATA_SEED, _NUM_ROWS + _NUM_HISTORY_ROWS, len(_IDS)
        )
        mapped = _map_columns(rows, _SCENARIO_BOUNDEDNESS)
        cls.data = mapped[:_NUM_ROWS]
        history = MetalogInputData.from_values(
            jnp.asarray(mapped[_NUM_ROWS:, 0]), DEFAULT_Y, False
        )
        cls.supplied = fit(history, _SCENARIO_ENTRIES[0])
        cls.entries = [cls.supplied, *_SCENARIO_ENTRIES[1:]]

    def test_supplied_marginal_is_kept_identical(self):
        """model.marginals[0] is the supplied metalog, bit for bit."""
        model = fit_copula(self.data, self.entries, list(_IDS))
        _assert_trees_identical(model.marginals[0], self.supplied)

    def test_value_below_the_supplied_lower_bound_fails_naming_column_0(self):
        """A column-0 value below the supplied marginal's bound 0 is rejected."""
        data = self.data.copy()
        data[5, 0] = -0.5
        with self.assertRaisesRegex(ValueError, r"column 0\b"):
            fit_copula(data, self.entries, list(_IDS))


def _json_numbers(node):
    """Yield every number in a parsed JSON value, at any depth.

    Args:
        node: A value json.loads returned.

    Yields:
        float: Each number, as a float.
    """
    if isinstance(node, dict):
        for value in node.values():
            yield from _json_numbers(value)
    elif isinstance(node, list):
        for value in node:
            yield from _json_numbers(value)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield float(node)


class SaveAndReloadScenarioTest(parameterized.TestCase):
    """Scenario 4, model part: dumps then loads, save then load."""

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's model once and serialize it."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.saved = cls.model.dumps()
        cls.points = cls.data[:_NUM_POINTS]

    def _reloaded(self, route):
        """Reload the model by one of the two routes.

        Args:
            route: "string" for dumps and loads, "file" for save and load.

        Returns:
            MetalogCopula: The reloaded model.
        """
        if route == "string":
            return MetalogCopula.loads(self.saved)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "model.json"
            self.model.save(path)
            return MetalogCopula.load(path)

    @parameterized.named_parameters(("dumps_loads", "string"), ("save_load", "file"))
    def test_reloaded_model_gives_identical_outputs(self, route):
        """logpdf, cdf and rvs (same seed) are bit-for-bit those of the original."""
        reloaded = self._reloaded(route)
        for method in ("logpdf", "cdf"):
            with self.subTest(method=method):
                np.testing.assert_array_equal(
                    getattr(reloaded, method)(self.points),
                    getattr(self.model, method)(self.points),
                )
        np.testing.assert_array_equal(
            reloaded.rvs(_rv_params(_NUM_DRAWS)),
            self.model.rvs(_rv_params(_NUM_DRAWS)),
        )

    def test_json_holds_the_ranks_but_no_data_value(self):
        """The parameters carry the ranks, and no number in the JSON is a datum."""
        saved = json.loads(self.saved)
        self.assertIn("ranks", saved["parameters"])
        data_values = set(self.data.ravel().tolist())
        self.assertEmpty(data_values.intersection(_json_numbers(saved)))

    def test_each_marginal_is_in_the_metalog_json_format(self):
        """Each marginal is its class name and json.loads(marginal.dumps())."""
        saved = json.loads(self.saved)
        self.assertLen(saved["marginals"], len(_IDS))
        for column, (stored, marginal) in enumerate(
            zip(saved["marginals"], self.model.marginals, strict=True)
        ):
            with self.subTest(column=column):
                self.assertEqual(
                    stored,
                    {
                        "type": type(marginal).__name__,
                        "model": json.loads(marginal.dumps()),
                    },
                )


def _scenario_condition(model, equal_value):
    """Return scenario 5's mixed condition on a 3-variable model.

    Column 0 is EQUAL at equal_value, column 1 an INTERVAL above its marginal's
    0.9 quantile, and column 2 FREE.

    Args:
        model: The fitted 3-variable copula.
        equal_value: Column 0's value, on its scale.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The modes, lower and upper
            arrays ``condition`` takes, each of shape (3,).
    """
    interval_lower = float(model.marginals[1].ppf(jnp.asarray(_INTERVAL_LEVEL)))
    modes = np.array([_EQUAL, _INTERVAL, _FREE])
    lower = np.array([equal_value, interval_lower, -np.inf])
    upper = np.full(len(modes), np.inf)
    return modes, lower, upper


def _level_condition(model, condition):
    """Return a condition given as marginal levels, on each variable's scale.

    Args:
        model: The fitted copula whose marginals map the levels.
        condition: One (mode, lower level, upper level) per variable. Level 0 is
            -inf, level 1 is +inf, and any other level is the marginal's
            quantile there. EQUAL reads its lower level.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The modes, lower and upper
            arrays ``condition`` takes, each of shape (d,).
    """

    def value(marginal, level):
        if level <= 0.0:
            return -np.inf
        if level >= 1.0:
            return np.inf
        return float(marginal.ppf(jnp.asarray(level)))

    modes = np.array([mode for mode, _, _ in condition])
    lower, upper = (
        np.array(
            [
                value(marginal, entry[side])
                for marginal, entry in zip(model.marginals, condition, strict=True)
            ]
        )
        for side in (1, 2)
    )
    return modes, lower, upper


def _to_variable_scale(model, uniforms):
    """Map copula-scale points to each variable's scale by its marginal ppf.

    Args:
        model: The fitted copula.
        uniforms: A (m, d) array in (0, 1).

    Returns:
        np.ndarray: The (m, d) points on the variables' scales.
    """
    return np.column_stack(
        [
            np.asarray(marginal.ppf(jnp.asarray(uniforms[:, j])))
            for j, marginal in enumerate(model.marginals)
        ]
    )


def _probability_rows(probabilities, dim):
    """Repeat each probability across d columns.

    Args:
        probabilities: The probabilities, shape (m,).
        dim: The number of variables.

    Returns:
        np.ndarray: A (m, d) array whose row i is probabilities[i].
    """
    return np.repeat(np.asarray(probabilities)[:, None], dim, axis=1)


def _reference(model, modes, lower, upper):
    """Return the NumPy reference of a conditioned empirical beta model.

    Args:
        model: The fitted empirical beta copula.
        modes: The ConditionMode values, shape (d,).
        lower: The EQUAL values and INTERVAL lower ends, shape (d,).
        upper: The INTERVAL upper ends, shape (d,).

    Returns:
        reference.EmpiricalBetaConditionalReference: The reference, on the
            model's unpadded ranks.
    """
    ranks = np.asarray(model.ranks)[: int(model.num_rows)]
    return reference.EmpiricalBetaConditionalReference(
        ranks, model.marginals, modes, lower, upper
    )


def _assert_quantiles_match(actual, expected, err_msg=""):
    """Assert quantiles within a relative 1e-8 of each column's largest magnitude.

    A column's quantiles can pass through 0, where a relative tolerance on each
    value means nothing, so the 1e-8 is taken of the column's scale.

    Args:
        actual: (..., d) quantiles.
        expected: (..., d) reference quantiles.
        err_msg: Context for a failure.
    """
    expected = np.asarray(expected)
    scale = np.max(np.abs(expected.reshape(-1, expected.shape[-1])), axis=0)
    error = np.abs(np.asarray(actual) - expected)
    bound = _CONDITIONAL_PPF_RTOL * scale + np.finfo(np.float64).tiny
    np.testing.assert_array_less(
        error, np.broadcast_to(bound, error.shape), err_msg=err_msg
    )


def _assert_samples_satisfy(test_case, samples, modes, lower, upper):
    """Assert EQUAL columns repeat their value and INTERVAL ones lie inside.

    Args:
        test_case: The running test case.
        samples: The (size, d) conditional samples.
        modes: The ConditionMode values, shape (d,).
        lower: The EQUAL values and INTERVAL lower ends, shape (d,).
        upper: The INTERVAL upper ends, shape (d,).
    """
    test_case.assertTrue(np.all(np.isfinite(samples)))
    for j, column in enumerate(samples.T):
        if modes[j] == _EQUAL:
            np.testing.assert_array_equal(column, np.full(len(column), lower[j]))
        elif modes[j] == _INTERVAL:
            test_case.assertTrue(np.all(column > lower[j]), msg=f"column {j}")
            test_case.assertTrue(np.all(column <= upper[j]), msg=f"column {j}")


class ConditionedSaveAndReloadScenarioTest(parameterized.TestCase):
    """Scenario 4, scenario part: a conditioned scenario reloaded."""

    @classmethod
    def setUpClass(cls):
        """Condition scenario 1's model on scenario 5's condition, and save it."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.condition = _scenario_condition(cls.model, _SCENARIO_EQUAL_VALUE)
        cls.scenario = cls.model.condition(*cls.condition)
        cls.saved = cls.scenario.dumps()
        cls.points = cls.data[:_NUM_POINTS]
        cls.probabilities = _probability_rows(_PROBABILITIES, len(_IDS))

    def _reloaded(self, route):
        """Reload the scenario by one of the two routes.

        Args:
            route: "string" for dumps and loads, "file" for save and load.

        Returns:
            ConditionalMetalogCopula: The reloaded scenario.
        """
        scenario_class = copula_base.ConditionalMetalogCopula
        if route == "string":
            return scenario_class.loads(self.saved)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "scenario.json"
            self.scenario.save(path)
            return scenario_class.load(path)

    @parameterized.named_parameters(("dumps_loads", "string"), ("save_load", "file"))
    def test_reloaded_scenario_gives_identical_outputs(self, route):
        """logpdf, cdf, ppf and rvs (same seed) are bit-for-bit the original's."""
        reloaded = self._reloaded(route)
        queries = {
            "logpdf": self.points,
            "cdf": self.points,
            "ppf": self.probabilities,
        }
        for method, query in queries.items():
            with self.subTest(method=method):
                np.testing.assert_array_equal(
                    getattr(reloaded, method)(query),
                    getattr(self.scenario, method)(query),
                )
        np.testing.assert_array_equal(
            reloaded.rvs(_rv_params(_NUM_DRAWS)),
            self.scenario.rvs(_rv_params(_NUM_DRAWS)),
        )

    def test_json_holds_the_parent_and_the_conditions_as_given(self):
        """The file holds the parent, the modes, and the bounds with null for ±inf."""
        saved = json.loads(self.saved)
        modes, lower, _ = self.condition
        self.assertEqual(saved["format"], "metalog_jax.copula.conditional")
        self.assertEqual(saved["format_version"], 1)
        self.assertEqual(saved["parent"], json.loads(self.model.dumps()))
        self.assertEqual(saved["modes"], modes.tolist())
        self.assertEqual(saved["lower"], [lower[0], lower[1], None])
        self.assertEqual(saved["upper"], [None, None, None])


class ConditioningScenarioTest(parameterized.TestCase):
    """Scenario 5, empirical beta: EQUAL, INTERVAL and FREE at once."""

    @classmethod
    def setUpClass(cls):
        """Condition scenario 1's model on column 0 = 14 and column 1 above q90."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.condition = _scenario_condition(cls.model, _SCENARIO_EQUAL_VALUE)
        cls.scenario = cls.model.condition(*cls.condition)

    def test_samples_satisfy_the_condition(self):
        """Every row has column 0 equal to 14 and column 1 above q90."""
        samples = np.asarray(self.scenario.rvs(_rv_params(_NUM_DRAWS)))
        self.assertEqual(samples.shape, (_NUM_DRAWS, len(_IDS)))
        _assert_samples_satisfy(self, samples, *self.condition)

    def test_cdf_inverts_ppf_of_the_free_variable(self):
        """cdf(ppf(p)) is p for the free column 2, at p = 0.9 among others."""
        probabilities = _probability_rows(_PROBABILITIES, len(_IDS))
        quantiles = self.scenario.ppf(probabilities)
        recovered = np.asarray(self.scenario.cdf(quantiles))
        # Empirical beta conditional cdf: an absolute 1e-10
        np.testing.assert_allclose(
            recovered[:, _FREE_COLUMN],
            probabilities[:, _FREE_COLUMN],
            rtol=0,
            atol=_CONDITIONAL_CDF_ATOL,
        )

    def test_a_second_pattern_compiles_nothing_new(self):
        """A jitted condition-and-evaluate compiles once for two mode patterns."""

        def evaluate(model, modes, lower, upper, points, probabilities):
            scenario = model.condition(modes, lower, upper)
            return (
                scenario.logpdf(points),
                scenario.cdf(points),
                scenario.ppf(probabilities),
            )

        jitted = jax.jit(checkify.checkify(evaluate))
        points = jnp.asarray(self.data[:_NUM_POINTS])
        probabilities = jnp.asarray(_probability_rows(_PROBABILITIES, len(_IDS)))
        second = _level_condition(self.model, _SECOND_PATTERN)
        for modes, lower, upper in (self.condition, second):
            error, _ = jitted(
                self.model,
                jnp.asarray(modes),
                jnp.asarray(lower),
                jnp.asarray(upper),
                points,
                probabilities,
            )
            error.throw()
        self.assertEqual(jitted._cache_size(), 1)


class ConditioningEdgesScenarioTest(parameterized.TestCase):
    """Scenario 6: the edges of conditioning, empirical beta."""

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's model, whose column 0 is bounded below by 0."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.uniforms = np.random.default_rng(_POINTS_SEED).uniform(
            _INTERIOR_LOW, _INTERIOR_HIGH, size=(_NUM_POINTS, len(_IDS))
        )
        cls.points = _to_variable_scale(cls.model, cls.uniforms)

    def _condition_column_0(self, mode, lower, upper):
        """Condition column 0 alone and leave the others FREE.

        Args:
            mode: Column 0's ConditionMode value.
            lower: Column 0's EQUAL value or INTERVAL lower end.
            upper: Column 0's INTERVAL upper end.

        Returns:
            ConditionalMetalogCopula: The scenario.
        """
        free = len(_IDS) - 1
        return self.model.condition(
            np.array([mode, *[_FREE] * free]),
            np.array([lower, *[-np.inf] * free]),
            np.array([upper, *[np.inf] * free]),
        )

    def test_equal_on_the_lower_bound_fails_as_below_it(self):
        """EQUAL at the bound 0 fails with the same error as EQUAL at -1."""
        errors = []
        for value in (0.0, -1.0):
            with self.assertRaises(ValueError) as raised:
                self._condition_column_0(_EQUAL, value, np.inf)
            errors.append(raised.exception)
        self.assertIs(type(errors[0]), type(errors[1]))

    def test_interval_from_the_lower_bound_is_accepted(self):
        """INTERVAL (0, inf) is a valid condition, and its samples lie above 0."""
        scenario = self._condition_column_0(_INTERVAL, 0.0, np.inf)
        samples = np.asarray(scenario.rvs(_rv_params(_NUM_DRAWS)))
        self.assertTrue(np.all(samples[:, 0] > 0.0))

    def test_interval_below_the_support_is_clipped_but_stored_as_given(self):
        """INTERVAL (-0.2, 5) gives the results of (0, 5), and keeps -0.2.

        Both lower ends are at or below the support, so both become the same
        copula-scale logit, -inf, and every output is identical.
        """
        clipped = self._condition_column_0(_INTERVAL, _BELOW_SUPPORT, _INTERVAL_TOP)
        at_bound = self._condition_column_0(_INTERVAL, 0.0, _INTERVAL_TOP)
        self.assertEqual(float(np.asarray(clipped.lower)[0]), _BELOW_SUPPORT)
        outputs = {
            "logpdf": lambda s: s.logpdf(self.points),
            "cdf": lambda s: s.cdf(self.points),
            "ppf": lambda s: s.ppf(self.uniforms),
            "rvs": lambda s: s.rvs(_rv_params(_NUM_DRAWS)),
        }
        for name, output in outputs.items():
            with self.subTest(method=name):
                np.testing.assert_array_equal(output(clipped), output(at_bound))

    @parameterized.named_parameters(
        ("every_mode_free", _FREE),
        ("whole_line_intervals", _INTERVAL),
    )
    def test_unconstrained_scenario_matches_the_model(self, mode):
        """Every variable FREE, or in (-inf, inf), gives the model's own outputs."""
        dim = len(_IDS)
        scenario = self.model.condition(
            np.full(dim, mode), np.full(dim, -np.inf), np.full(dim, np.inf)
        )
        # A scenario with every mode FREE, or whole-line intervals: logpdf an
        # absolute 1e-8, cdf an absolute 1e-10, ppf a relative 1e-8
        np.testing.assert_allclose(
            np.asarray(scenario.logpdf(self.points)),
            np.asarray(self.model.logpdf(self.points)),
            rtol=0,
            atol=_CONDITIONAL_LOGPDF_ATOL,
        )
        np.testing.assert_allclose(
            np.asarray(scenario.cdf(self.points)),
            self.uniforms,
            rtol=0,
            atol=_CONDITIONAL_CDF_ATOL,
        )
        _assert_quantiles_match(scenario.ppf(self.uniforms), self.points)

    def test_every_mode_equal_repeats_the_values(self):
        """Every variable EQUAL: rvs rows repeat the values, and logpdf is 0."""
        dim = len(_IDS)
        values = self.points[0]
        scenario = self.model.condition(
            np.full(dim, _EQUAL), values, np.full(dim, np.inf)
        )
        samples = np.asarray(scenario.rvs(_rv_params(_NUM_DRAWS)))
        np.testing.assert_array_equal(samples, np.tile(values, (_NUM_DRAWS, 1)))
        np.testing.assert_array_equal(
            np.asarray(scenario.logpdf(self.points)), np.zeros(_NUM_POINTS)
        )

    def test_far_tail_interval_keeps_accurate_quantiles(self):
        """Column 1 above its 1 - 1e-12 quantile: ppf matches the reference.

        The interval's probability is 1e-12, the edge of the conditional
        accuracy promise, so p from 0.001 to 0.999 is held to a relative 1e-8.
        At p = 1 - 1e-6 the quantile is only promised valid: finite and inside
        the interval.
        """
        dim = len(_IDS)
        far_tail = float(
            self.model.marginals[1].ppf(jnp.asarray(1.0 - _FAR_TAIL_PROBABILITY))
        )
        modes = np.array([_FREE, _INTERVAL, _FREE])
        lower = np.array([-np.inf, far_tail, -np.inf])
        upper = np.full(dim, np.inf)
        scenario = self.model.condition(modes, lower, upper)
        probabilities = _probability_rows(_PROBABILITIES, dim)
        expected = _reference(self.model, modes, lower, upper).ppf(probabilities)
        _assert_quantiles_match(scenario.ppf(probabilities), expected)
        extreme = np.asarray(
            scenario.ppf(_probability_rows([_EXTREME_PROBABILITY], dim))
        )[0]
        self.assertTrue(np.all(np.isfinite(extreme)))
        self.assertGreater(extreme[1], far_tail)
        self.assertLessEqual(extreme[1], float(self.model.marginals[1].upper_bound))

    def test_interval_of_negligible_probability_fails(self):
        """Columns 0 and 2 both in their e^-400 upper tails: below 1e-300, rejected.

        Each tail alone has probability e^-400, about 1e-174, and the two
        together at most n e^-800, about 1e-344.
        """
        tails = [
            float(marginal._ppf_logit(jnp.asarray(_TAIL_LOGIT)))
            for marginal in self.model.marginals
        ]
        modes = np.array([_INTERVAL, _FREE, _INTERVAL])
        lower = np.array([tails[0], -np.inf, tails[2]])
        with self.assertRaises(ValueError):
            self.model.condition(modes, lower, np.full(len(_IDS), np.inf))

    def test_batch_of_conditions_matches_conditions_one_at_a_time(self):
        """(4, 3) arrays give a scenario whose slice k matches condition k alone.

        A batch of conditions is promised to match, not to be identical, so each
        output is held to its tolerance: logpdf an absolute 1e-8, cdf an
        absolute 1e-10, ppf and rvs a relative 1e-8. A batched scenario's leaves
        carry the leading axis, so it's evaluated through jax.vmap.
        """
        conditions = [
            _scenario_condition(self.model, _SCENARIO_EQUAL_VALUE),
            *(_level_condition(self.model, levels) for levels in _BATCH_CONDITIONS),
        ]
        modes, lower, upper = (
            np.stack(parts) for parts in zip(*conditions, strict=True)
        )
        batched = self.model.condition(modes, lower, upper)
        outputs = {
            "logpdf": lambda s: s.logpdf(self.points),
            "cdf": lambda s: s.cdf(self.points),
            "ppf": lambda s: s.ppf(self.uniforms),
            "rvs": lambda s: s.rvs(_rv_params(_NUM_DRAWS)),
        }
        batched_outputs = {
            name: np.asarray(jax.vmap(output)(batched))
            for name, output in outputs.items()
        }
        for k, condition in enumerate(conditions):
            single = self.model.condition(*condition)
            message = f"condition {k}"
            np.testing.assert_allclose(
                batched_outputs["logpdf"][k],
                np.asarray(outputs["logpdf"](single)),
                rtol=0,
                atol=_CONDITIONAL_LOGPDF_ATOL,
                err_msg=message,
            )
            np.testing.assert_allclose(
                batched_outputs["cdf"][k],
                np.asarray(outputs["cdf"](single)),
                rtol=0,
                atol=_CONDITIONAL_CDF_ATOL,
                err_msg=message,
            )
            for name in ("ppf", "rvs"):
                _assert_quantiles_match(
                    batched_outputs[name][k],
                    outputs[name](single),
                    err_msg=f"{message}, {name}",
                )


class _ConditionedCase(NamedTuple):
    """A boundedness type's model, condition, scenario and NumPy reference.

    Attributes:
        model: The fitted 3-variable copula.
        condition: The modes, lower and upper arrays.
        scenario: The conditioned scenario.
        expected: The NumPy reference of the same condition.
    """

    model: MetalogCopula
    condition: tuple
    scenario: object
    expected: reference.EmpiricalBetaConditionalReference


class BoundednessMethodTermOrderTest(parameterized.TestCase):
    """Every boundedness type, fit method and term order, at d = 2."""

    @classmethod
    def setUpClass(cls):
        """Fit and sample each of the 24 cases once.

        Both columns of a case share its settings, broadcast as one entry, and
        are mapped into its support from the same multivariate t rows.
        """
        super().setUpClass()
        rows = _multivariate_t_rows(
            _CROSS_PRODUCT_DATA_SEED,
            _CROSS_PRODUCT_NUM_ROWS,
            len(_CROSS_PRODUCT_IDS),
        )
        cls.fits = {}
        for boundedness, method, order in _CROSS_PRODUCT:
            data = _map_columns(rows, (boundedness,) * len(_CROSS_PRODUCT_IDS))
            entry = _support_params(boundedness, method, order)
            model = fit_copula(data, entry, list(_CROSS_PRODUCT_IDS))
            samples = np.asarray(model.rvs(_rv_params(_CROSS_PRODUCT_NUM_DRAWS)))
            cls.fits[boundedness, method, order] = (model, samples)

    @parameterized.named_parameters(*_CROSS_PRODUCT_CASES)
    def test_samples_lie_inside_the_support(self, boundedness, method, order):
        """Every sampled value is finite and strictly inside its support."""
        _, samples = self.fits[boundedness, method, order]
        entry = _support_params(boundedness, method, order)
        self.assertEqual(
            samples.shape, (_CROSS_PRODUCT_NUM_DRAWS, len(_CROSS_PRODUCT_IDS))
        )
        self.assertTrue(np.all(np.isfinite(samples)))
        if boundedness in {
            MetalogBoundedness.STRICTLY_LOWER_BOUND,
            MetalogBoundedness.BOUNDED,
        }:
            self.assertTrue(np.all(samples > entry.lower_bound))
        if boundedness in {
            MetalogBoundedness.STRICTLY_UPPER_BOUND,
            MetalogBoundedness.BOUNDED,
        }:
            self.assertTrue(np.all(samples < entry.upper_bound))

    @parameterized.named_parameters(*_CROSS_PRODUCT_CASES)
    def test_each_sampled_column_follows_its_marginal(self, boundedness, method, order):
        """A KS test doesn't reject either sampled column against its marginal."""
        model, samples = self.fits[boundedness, method, order]
        for column, marginal in enumerate(model.marginals):
            with self.subTest(column=column):
                _assert_settings_match(
                    self, marginal, _support_params(boundedness, method, order)
                )
                pvalue = _ks_pvalue(samples[:, column], marginal)
                self.assertGreater(pvalue, _KS_ALPHA)


class ConditioningBoundednessTest(parameterized.TestCase):
    """Scenario 5's mixed condition on each boundedness type, against the reference.

    Every column of a case shares its boundedness type, so the type is
    conditioned (column 0 EQUAL, column 1 INTERVAL) and queried (column 1
    INTERVAL, column 2 FREE) at once.
    """

    @classmethod
    def setUpClass(cls):
        """Fit, condition and build the reference for each boundedness type once.

        Each case's columns are mapped into its support from the same
        multivariate t rows. Column 0 is EQUAL at its marginal's 0.75 quantile,
        column 1 an INTERVAL above its 0.9 quantile to +inf, which a bounded or
        upper-bounded marginal clips to its support, and column 2 FREE.
        """
        super().setUpClass()
        rows = _multivariate_t_rows(
            _CONDITIONING_DATA_SEED, _CONDITIONING_NUM_ROWS, len(_IDS)
        )
        cls.cases = {}
        for boundedness in MetalogBoundedness:
            data = _map_columns(rows, (boundedness,) * len(_IDS))
            entry = _support_params(
                boundedness, MetalogFitMethod.Feasible, TermOrder.METALOG_2
            )
            model = fit_copula(data, entry, list(_IDS))
            equal_value = float(model.marginals[0].ppf(jnp.asarray(_EQUAL_LEVEL)))
            condition = _scenario_condition(model, equal_value)
            cls.cases[boundedness] = _ConditionedCase(
                model=model,
                condition=condition,
                scenario=model.condition(*condition),
                expected=_reference(model, *condition),
            )

    def _grid_points(self, case):
        """Points below, inside and above column 1's interval, and inside it.

        Args:
            case: The boundedness type's conditioned case.

        Returns:
            np.ndarray: The grid's quantiles on each variable's scale, then the
                reference's conditional quantiles at interior probabilities.
        """
        dim = len(_IDS)
        grid = _to_variable_scale(case.model, _probability_rows(_GRID_LEVELS, dim))
        inside = case.expected.ppf(_probability_rows(_INTERIOR_PROBABILITIES, dim))
        return np.concatenate([grid, inside])

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_samples_satisfy_the_condition(self, boundedness):
        """EQUAL repeats its value and INTERVAL lies in (lower, upper]."""
        case = self.cases[boundedness]
        samples = np.asarray(case.scenario.rvs(_rv_params(_CROSS_PRODUCT_NUM_DRAWS)))
        self.assertEqual(samples.shape, (_CROSS_PRODUCT_NUM_DRAWS, len(_IDS)))
        _assert_samples_satisfy(self, samples, *case.condition)

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_ppf_matches_the_reference(self, boundedness):
        """Each variable's conditional quantile, at p from 0.001 to 0.999."""
        case = self.cases[boundedness]
        probabilities = _probability_rows(_PROBABILITIES, len(_IDS))
        # Empirical beta conditional ppf: a relative 1e-8 for p in [0.001, 0.999]
        _assert_quantiles_match(
            case.scenario.ppf(probabilities), case.expected.ppf(probabilities)
        )

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_cdf_matches_the_reference(self, boundedness):
        """Each variable's conditional CDF, 0 below the interval and 1 above it."""
        case = self.cases[boundedness]
        points = self._grid_points(case)
        # Empirical beta conditional cdf: an absolute 1e-10
        np.testing.assert_allclose(
            np.asarray(case.scenario.cdf(points)),
            case.expected.cdf(points),
            rtol=0,
            atol=_CONDITIONAL_CDF_ATOL,
        )

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_logpdf_matches_the_reference(self, boundedness):
        """The conditional log density, -inf outside the conditioned support."""
        case = self.cases[boundedness]
        points = self._grid_points(case)
        # Empirical beta conditional logpdf: an absolute 1e-8 on the log density
        # Both are -inf at the same points.
        np.testing.assert_allclose(
            np.asarray(case.scenario.logpdf(points)),
            case.expected.logpdf(points),
            rtol=0,
            atol=_CONDITIONAL_LOGPDF_ATOL,
        )


# Student-t family: scenarios 2, 4 and 5, the coverage matrix, and EQUAL
# conditioning on each boundedness type


def _dependence_matrix(dim, dependence):
    """Return a correlation matrix with one pairwise strength and alternating signs.

    For rho >= 0 every pair has correlation rho, the identity at 0. For rho < 0
    neighbouring columns have correlation rho and columns two apart |rho|.

    Args:
        dim: The number of columns d.
        dependence: The correlation rho of columns 0 and 1.

    Returns:
        np.ndarray: The (d, d) correlation matrix.
    """
    signs = np.where(np.arange(dim) % 2 == 0, 1.0, -1.0 if dependence < 0 else 1.0)
    matrix = abs(dependence) * np.outer(signs, signs)
    np.fill_diagonal(matrix, 1.0)
    return matrix


@functools.cache
def _student_t_rows(dim, dependence):
    """Draw the matrix's multivariate t rows of one dimension and dependence.

    Args:
        dim: The number of columns d.
        dependence: The dependence passed to ``_dependence_matrix``.

    Returns:
        np.ndarray: A (1,000, d) sample on the real line, with
            _DEGREES_OF_FREEDOM.
    """
    distribution = stats.multivariate_t(
        loc=np.zeros(dim),
        shape=_dependence_matrix(dim, dependence),
        df=_DEGREES_OF_FREEDOM,
        seed=np.random.default_rng(_STUDENT_T_DATA_SEED),
    )
    return distribution.rvs(size=_CROSS_PRODUCT_NUM_ROWS)


@functools.cache
def _student_t_case(boundedness, method, order, dim, dependence):
    """Fit and sample one case of the Student-t matrix, once.

    Every column shares the case's settings, broadcast as one entry, and is
    mapped into its support from the same multivariate t rows.

    Args:
        boundedness: The marginals' boundedness type.
        method: The marginals' fit method.
        order: The marginals' term order.
        dim: The number of columns d.
        dependence: The dependence of the data.

    Returns:
        tuple: The (1,000, d) data, the Student-t model with nu by profile
            likelihood, and its (2,000, d) samples.
    """
    data = _map_columns(_student_t_rows(dim, dependence), (boundedness,) * dim)
    entry = _support_params(boundedness, method, order)
    model = fit_copula(data, entry, list(_STUDENT_T_IDS[:dim]), family=_STUDENT_T)
    samples = np.asarray(model.rvs(_rv_params(_CROSS_PRODUCT_NUM_DRAWS)))
    return data, model, samples


def _kendall_correlation(data):
    """Return rho = sin(pi tau_b / 2) of every pair, from scipy's tau-b.

    Args:
        data: The (n, d) data.

    Returns:
        np.ndarray: The (d, d) matrix, with a unit diagonal.
    """
    dim = data.shape[1]
    rho = np.eye(dim)
    for j, k in itertools.combinations(range(dim), 2):
        tau = stats.kendalltau(data[:, j], data[:, k], variant="b").statistic
        rho[j, k] = rho[k, j] = np.sin(np.pi * tau / 2.0)
    return rho


def _t_copula_log_density(u, correlation, df):
    """Return the t copula log density: the multivariate t over its t marginals.

    Args:
        u: The (m, d) copula points.
        correlation: The (d, d) correlation matrix.
        df: The degrees of freedom nu.

    Returns:
        np.ndarray: The (m,) log densities.
    """
    q = stats.t.ppf(u, df)
    joint = stats.multivariate_t(shape=correlation, df=df).logpdf(q)
    return np.atleast_1d(joint) - stats.t.logpdf(q, df).sum(axis=-1)


def _marginal_uniforms(model, x):
    """Return each column's marginal CDF at the points.

    Args:
        model: The fitted copula.
        x: The (m, d) points on the variables' scales.

    Returns:
        np.ndarray: The (m, d) copula-scale points.
    """
    return np.column_stack(
        [
            np.asarray(marginal.cdf(jnp.asarray(x[:, j])))
            for j, marginal in enumerate(model.marginals)
        ]
    )


def _student_t_logpdf_reference(model, x):
    """Return scipy's joint log density of a Student-t model.

    The t copula at u_j = F_j(x_j), plus each marginal's log density, which a
    metalog's ``logpdf`` takes at the probability u_j.

    Args:
        model: The Student-t model, for its marginals, correlation and nu.
        x: The (m, d) points on the variables' scales.

    Returns:
        np.ndarray: The (m,) log densities.
    """
    u = _marginal_uniforms(model, x)
    marginal_log_density = sum(
        np.asarray(marginal.logpdf(jnp.asarray(u[:, j])))
        for j, marginal in enumerate(model.marginals)
    )
    copula = _t_copula_log_density(u, np.asarray(model.correlation), float(model.df))
    return copula + marginal_log_density


def _marginal_logits(marginals, x):
    """Return each column's copula-scale logit, logit(F_j(x_j)), from ``_cdf_logit``.

    Args:
        marginals: The fitted marginals.
        x: The (m, d) values.

    Returns:
        np.ndarray: The (m, d) logits.
    """
    x = np.asarray(x, dtype=np.float64)
    return np.column_stack(
        [
            np.asarray(marginal._cdf_logit(jnp.asarray(x[:, j])))
            for j, marginal in enumerate(marginals)
        ]
    )


def _t_quantiles(logits, df):
    """Return the t-scale points q = t_nu^-1(u) of copula-scale logits.

    Each tail is taken from its own side, so neither rounds near 1.

    Args:
        logits: The (m, d) copula-scale logits.
        df: The degrees of freedom nu.

    Returns:
        np.ndarray: The (m, d) t-scale points.
    """
    lower_side = stats.t.ppf(special.expit(logits), df)
    upper_side = stats.t.isf(special.expit(-logits), df)
    return np.where(logits < 0.0, lower_side, upper_side)


class _StudentTValueReference:
    """The Student-t EQUAL conditional reference on each variable's scale.

    Values become t-scale points through each marginal's ``_cdf_logit`` and
    t_nu^-1, and t-scale quantiles become values through t_nu and
    ``_ppf_logit``. Between them is ``reference.StudentTConditionalReference``,
    the index-sliced conditional of Kotz & Nadarajah (2004), on the model's own
    correlation and nu.

    Attributes:
        marginals: The model's marginals.
        lower: The EQUAL values on the variables' scales, shape (d,).
        equal: The EQUAL mask, shape (d,).
        t: The conditional on the t scale.
    """

    def __init__(self, model, modes, lower):
        """Condition the reference on EQUAL values, the rest FREE.

        Args:
            model: The Student-t model.
            modes: The ConditionMode values, EQUAL or FREE, shape (d,).
            lower: The EQUAL values on the variables' scales, shape (d,).
        """
        self.marginals = model.marginals
        self.lower = np.asarray(lower, dtype=np.float64)
        self.equal = np.asarray(modes) == _EQUAL
        parent_df = float(model.df)
        inside = np.where(self.equal, self.lower, self._interior_values())
        values = _t_quantiles(_marginal_logits(self.marginals, inside[None]), parent_df)
        self.t = reference.StudentTConditionalReference(
            np.asarray(model.correlation),
            parent_df,
            np.asarray(modes),
            np.where(self.equal, values[0], 0.0),
        )

    def _interior_values(self):
        """Return each marginal's median, a stand-in for the FREE entries.

        Returns:
            np.ndarray: The (d,) medians.
        """
        return np.array(
            [float(marginal.ppf(jnp.asarray(0.5))) for marginal in self.marginals]
        )

    def cdf(self, x):
        """Return each variable's conditional CDF; a step at an EQUAL value.

        Args:
            x: The (m, d) values.

        Returns:
            np.ndarray: The (m, d) CDFs.
        """
        x = np.asarray(x, dtype=np.float64)
        q = _t_quantiles(_marginal_logits(self.marginals, x), self.t.parent_df)
        step = (x >= self.lower).astype(np.float64)
        return np.where(self.equal, step, self.t.cdf(q))

    def ppf(self, p):
        """Return each variable's conditional quantile; the value for EQUAL.

        Args:
            p: The (m, d) probabilities.

        Returns:
            np.ndarray: The (m, d) quantiles.
        """
        q = self.t.ppf(p)
        df = self.t.parent_df
        logits = stats.t.logcdf(q, df) - stats.t.logsf(q, df)
        values = np.column_stack(
            [
                np.asarray(marginal._ppf_logit(jnp.asarray(logits[:, j])))
                for j, marginal in enumerate(self.marginals)
            ]
        )
        return np.where(self.equal, self.lower, values)

    def logpdf(self, x):
        """Return the free variables' conditional log density; EQUAL ignored.

        The conditional copula log density plus each free marginal's log
        density, from ``_logpdf_logit``.

        Args:
            x: The (m, d) values inside every free marginal's support.

        Returns:
            np.ndarray: The (m,) log densities.
        """
        x = np.where(self.equal, self._interior_values(), np.asarray(x, np.float64))
        logits = _marginal_logits(self.marginals, x)
        log_density = self.t.copula_logpdf(_t_quantiles(logits, self.t.parent_df))
        for j in self.t.free_index:
            log_density = log_density + np.asarray(
                self.marginals[j]._logpdf_logit(jnp.asarray(logits[:, j]))
            )
        return log_density


def _equal_condition(values):
    """Return an EQUAL condition on the variables with a finite value.

    Args:
        values: One value per variable; NaN leaves the variable FREE.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The modes, lower and upper
            arrays ``condition`` takes, with ±inf in every unused entry.
    """
    values = np.asarray(values, dtype=np.float64)
    equal = np.isfinite(values)
    modes = np.where(equal, _EQUAL, _FREE)
    lower = np.where(equal, values, -np.inf)
    return modes, lower, np.full(len(values), np.inf)


def _scenario_equal_condition():
    """Return scenario 5's EQUAL part for the Student-t family.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Column 0 EQUAL at 14, columns
            1 and 2 FREE.
    """
    return _equal_condition([_SCENARIO_EQUAL_VALUE, np.nan, np.nan])


class StudentTDensityScenarioTest(parameterized.TestCase):
    """Scenario 2, Student-t: densities and CDFs at interior points."""

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's data with the t family and place 100 interior points."""
        super().setUpClass()
        _, cls.model = _student_t_scenario_fit()
        rng = np.random.default_rng(_POINTS_SEED)
        cls.uniforms = rng.uniform(
            _INTERIOR_LOW, _INTERIOR_HIGH, size=(_NUM_POINTS, len(_IDS))
        )
        cls.points = _to_variable_scale(cls.model, cls.uniforms)

    def test_fit_returns_a_student_t_model(self):
        """The model is a StudentTMetalogCopula with nu from the profile likelihood."""
        self.assertIsInstance(self.model, _student_t().StudentTMetalogCopula)
        self.assertEqual(
            self.model.df_method, DegreesOfFreedomMethod.PROFILE_LIKELIHOOD
        )
        self.assertIn(float(self.model.df), _DfGrid.VALUES.value)

    def test_log_density_is_finite_and_density_positive(self):
        """The log density is finite and the density positive at interior points."""
        logpdf = np.asarray(self.model.logpdf(self.points))
        pdf = np.asarray(self.model.pdf(self.points))
        self.assertEqual(logpdf.shape, (_NUM_POINTS,))
        self.assertTrue(np.all(np.isfinite(logpdf)))
        self.assertTrue(np.all(pdf > 0.0))

    def test_logpdf_matches_scipy(self):
        """The log density is scipy's copula density plus the marginals'."""
        np.testing.assert_allclose(
            np.asarray(self.model.logpdf(self.points)),
            _student_t_logpdf_reference(self.model, self.points),
            rtol=0,
            atol=_STUDENT_T_LOGPDF_ATOL,
        )

    def test_copula_logpdf_matches_scipy(self):
        """copula_logpdf is scipy's multivariate t over its t marginals."""
        np.testing.assert_allclose(
            np.asarray(self.model.copula_logpdf(self.uniforms)),
            _t_copula_log_density(
                self.uniforms,
                np.asarray(self.model.correlation),
                float(self.model.df),
            ),
            rtol=0,
            atol=_STUDENT_T_LOGPDF_ATOL,
        )

    @parameterized.named_parameters(("cdf", "cdf"), ("copula_cdf", "copula_cdf"))
    def test_cdf_lies_in_the_unit_interval(self, method):
        """The joint and copula CDFs are in [0, 1] at every interior point."""
        points = self.uniforms if method == "copula_cdf" else self.points
        values = np.asarray(getattr(self.model, method)(points))
        self.assertEqual(values.shape, (_NUM_POINTS,))
        self.assertTrue(np.all((values >= 0.0) & (values <= 1.0)))

    @parameterized.named_parameters(
        ("exp", 0),
        ("logistic", 1),
        ("identity", 2),
    )
    def test_cdf_does_not_decrease_as_a_coordinate_grows(self, column):
        """Stepping one coordinate up never lowers the joint cdf."""
        stepped_uniforms = self.uniforms.copy()
        stepped_uniforms[:, column] += _PROBABILITY_STEP
        stepped = _to_variable_scale(self.model, stepped_uniforms)
        before = np.asarray(self.model.cdf(self.points))
        after = np.asarray(self.model.cdf(stepped))
        self.assertTrue(np.all(after >= before - _STUDENT_T_CDF_MONOTONE_ATOL))

    def test_cdf_with_error_bounds_its_error_and_gives_the_cdf(self):
        """cdf_with_error's estimate is at most 1e-4 and its p is cdf's bits."""
        probabilities, error = self.model.cdf_with_error(self.points)
        self.assertTrue(np.all(np.asarray(error) <= _STUDENT_T_CDF_ERROR))
        np.testing.assert_array_equal(
            np.asarray(probabilities), np.asarray(self.model.cdf(self.points))
        )

    def test_a_point_alone_gives_its_batch_cdf(self):
        """One point evaluated alone gives the identical t cdf."""
        batch = np.asarray(self.model.cdf(self.points))
        alone = np.asarray(self.model.cdf(self.points[:1]))
        np.testing.assert_array_equal(alone, batch[:1])

    def test_cdf_above_twenty_variables_is_a_repeatable_probability(self):
        """At d = 25 the cdf is in [0, 1], repeats, and has an error estimate."""
        rng = np.random.default_rng(_STUDENT_T_DATA_SEED)
        shared = rng.standard_normal((_STUDENT_T_WIDE_ROWS, 1))
        data = shared + rng.standard_normal((_STUDENT_T_WIDE_ROWS, _STUDENT_T_WIDE_DIM))
        model = fit_copula(
            data,
            _SCENARIO_ENTRIES[-1],
            list(range(1, _STUDENT_T_WIDE_DIM + 1)),
            family=_STUDENT_T,
        )
        points = data[:_NUM_POINTS]
        first = np.asarray(model.cdf(points))
        probabilities, error = model.cdf_with_error(points)
        self.assertTrue(np.all((first >= 0.0) & (first <= 1.0)))
        np.testing.assert_array_equal(np.asarray(model.cdf(points)), first)
        np.testing.assert_array_equal(np.asarray(probabilities), first)
        self.assertEqual(np.asarray(error).shape, (_NUM_POINTS,))
        self.assertTrue(np.all(np.isfinite(np.asarray(error))))


class StudentTSaveAndReloadScenarioTest(parameterized.TestCase):
    """Scenario 4, Student-t model: dumps then loads, save then load."""

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's data with the t family once and serialize the model."""
        super().setUpClass()
        cls.data, cls.model = _student_t_scenario_fit()
        cls.saved = cls.model.dumps()
        cls.points = cls.data[:_NUM_POINTS]

    def _reloaded(self, route):
        """Reload the model by one of the two routes.

        Args:
            route: "string" for dumps and loads, "file" for save and load.

        Returns:
            MetalogCopula: The reloaded model.
        """
        if route == "string":
            return MetalogCopula.loads(self.saved)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "model.json"
            self.model.save(path)
            return MetalogCopula.load(path)

    @parameterized.named_parameters(("dumps_loads", "string"), ("save_load", "file"))
    def test_reloaded_model_gives_identical_outputs(self, route):
        """The logpdf and rvs (same seed) are bit-for-bit the original's.

        The joint cdf isn't compared: the multivariate t CDF isn't built yet.
        """
        reloaded = self._reloaded(route)
        self.assertIsInstance(reloaded, _student_t().StudentTMetalogCopula)
        np.testing.assert_array_equal(
            reloaded.logpdf(self.points), self.model.logpdf(self.points)
        )
        np.testing.assert_array_equal(
            reloaded.rvs(_rv_params(_NUM_DRAWS)),
            self.model.rvs(_rv_params(_NUM_DRAWS)),
        )

    def test_parameters_hold_exactly_the_t_fields_and_no_data_value(self):
        """The parameters are correlation, df, df_method and projected; no datum."""
        saved = json.loads(self.saved)
        self.assertCountEqual(
            saved["parameters"], ("correlation", "df", "df_method", "projected")
        )
        data_values = set(self.data.ravel().tolist())
        self.assertEmpty(data_values.intersection(_json_numbers(saved)))

    def test_each_marginal_is_in_the_metalog_json_format(self):
        """Each marginal is its class name and json.loads(marginal.dumps())."""
        saved = json.loads(self.saved)
        self.assertLen(saved["marginals"], len(_IDS))
        for column, (stored, marginal) in enumerate(
            zip(saved["marginals"], self.model.marginals, strict=True)
        ):
            with self.subTest(column=column):
                self.assertEqual(
                    stored,
                    {
                        "type": type(marginal).__name__,
                        "model": json.loads(marginal.dumps()),
                    },
                )


class StudentTConditionedSaveAndReloadScenarioTest(parameterized.TestCase):
    """Scenario 4, Student-t scenario: an EQUAL scenario reloaded."""

    @classmethod
    def setUpClass(cls):
        """Condition the t model on column 0 = 14 and save the scenario."""
        super().setUpClass()
        cls.data, cls.model = _student_t_scenario_fit()
        cls.condition = _scenario_equal_condition()
        cls.scenario = cls.model.condition(*cls.condition)
        cls.saved = cls.scenario.dumps()
        cls.points = cls.data[:_NUM_POINTS]
        cls.probabilities = _probability_rows(_PROBABILITIES, len(_IDS))

    def _reloaded(self, route):
        """Reload the scenario by one of the two routes.

        Args:
            route: "string" for dumps and loads, "file" for save and load.

        Returns:
            ConditionalMetalogCopula: The reloaded scenario.
        """
        scenario_class = copula_base.ConditionalMetalogCopula
        if route == "string":
            return scenario_class.loads(self.saved)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "scenario.json"
            self.scenario.save(path)
            return scenario_class.load(path)

    @parameterized.named_parameters(("dumps_loads", "string"), ("save_load", "file"))
    def test_reloaded_scenario_gives_identical_outputs(self, route):
        """logpdf, cdf, ppf and rvs (same seed) are bit-for-bit the original's."""
        reloaded = self._reloaded(route)
        self.assertIsInstance(reloaded, _student_t().StudentTConditionalMetalogCopula)
        queries = {
            "logpdf": self.points,
            "cdf": self.points,
            "ppf": self.probabilities,
        }
        for method, query in queries.items():
            with self.subTest(method=method):
                np.testing.assert_array_equal(
                    getattr(reloaded, method)(query),
                    getattr(self.scenario, method)(query),
                )
        np.testing.assert_array_equal(
            reloaded.rvs(_rv_params(_NUM_DRAWS)),
            self.scenario.rvs(_rv_params(_NUM_DRAWS)),
        )

    def test_json_holds_the_parent_and_the_conditions_as_given(self):
        """The file holds the parent, the modes, and the bounds with null for ±inf."""
        saved = json.loads(self.saved)
        modes, _, _ = self.condition
        self.assertEqual(saved["format"], "metalog_jax.copula.conditional")
        self.assertEqual(saved["format_version"], 1)
        self.assertEqual(saved["parent"], json.loads(self.model.dumps()))
        self.assertEqual(saved["modes"], modes.tolist())
        self.assertEqual(saved["lower"], [_SCENARIO_EQUAL_VALUE, None, None])
        self.assertEqual(saved["upper"], [None, None, None])


class StudentTConditioningScenarioTest(parameterized.TestCase):
    """Scenario 5, Student-t: INTERVAL rejected, EQUAL exact."""

    @classmethod
    def setUpClass(cls):
        """Condition the t model on column 0 = 14, columns 1 and 2 FREE."""
        super().setUpClass()
        cls.data, cls.model = _student_t_scenario_fit()
        cls.condition = _scenario_equal_condition()
        cls.scenario = cls.model.condition(*cls.condition)

    def test_scenario_5_condition_fails_with_the_interval_error(self):
        """The mixed EQUAL, INTERVAL and FREE call points to the empirical beta family."""
        with self.assertRaisesRegex(ValueError, r"(?i)empirical[ _]beta"):
            self.model.condition(
                *_scenario_condition(self.model, _SCENARIO_EQUAL_VALUE)
            )

    def test_samples_satisfy_the_condition(self):
        """Every row has column 0 equal to 14."""
        samples = np.asarray(self.scenario.rvs(_rv_params(_NUM_DRAWS)))
        self.assertEqual(samples.shape, (_NUM_DRAWS, len(_IDS)))
        _assert_samples_satisfy(self, samples, *self.condition)

    def test_cdf_inverts_ppf_of_the_free_variables(self):
        """cdf(ppf(p)) is p for the free columns 1 and 2, at p = 0.9 among others."""
        probabilities = _probability_rows(_PROBABILITIES, len(_IDS))
        recovered = np.asarray(self.scenario.cdf(self.scenario.ppf(probabilities)))
        # Student-t EQUAL conditional cdf: an absolute 1e-10
        np.testing.assert_allclose(
            recovered[:, 1:], probabilities[:, 1:], rtol=0, atol=_CONDITIONAL_CDF_ATOL
        )

    def test_a_second_pattern_compiles_nothing_new(self):
        """A jitted condition-and-evaluate compiles once for two EQUAL patterns."""

        def evaluate(model, modes, lower, upper, points, probabilities):
            scenario = model.condition(modes, lower, upper)
            return (
                scenario.logpdf(points),
                scenario.cdf(points),
                scenario.ppf(probabilities),
            )

        jitted = jax.jit(checkify.checkify(evaluate))
        points = jnp.asarray(self.data[:_NUM_POINTS])
        probabilities = jnp.asarray(_probability_rows(_PROBABILITIES, len(_IDS)))
        second = _level_condition(
            self.model, ((_FREE, 0.0, 1.0), (_EQUAL, 0.5, 1.0), (_EQUAL, 0.3, 1.0))
        )
        for modes, lower, upper in (self.condition, second):
            error, _ = jitted(
                self.model,
                jnp.asarray(modes),
                jnp.asarray(lower),
                jnp.asarray(upper),
                points,
                probabilities,
            )
            error.throw()
        self.assertEqual(jitted._cache_size(), 1)


class StudentTBoundednessMethodTermOrderTest(parameterized.TestCase):
    """The coverage matrix for Student-t: every marginal kind, d and dependence."""

    @parameterized.named_parameters(*_STUDENT_T_CASES)
    def test_fit_takes_rho_from_tau_and_nu_from_the_grid(self, *case):
        """The correlation is sin(pi tau_b / 2) of the data, and nu a grid value."""
        data, model, _ = _student_t_case(*case)
        self.assertFalse(bool(model.projected))
        np.testing.assert_allclose(
            np.asarray(model.correlation),
            _kendall_correlation(data),
            rtol=0,
            atol=_RHO_ATOL,
        )
        self.assertEqual(model.df_method, DegreesOfFreedomMethod.PROFILE_LIKELIHOOD)
        self.assertIn(float(model.df), _DfGrid.VALUES.value)

    @parameterized.named_parameters(*_STUDENT_T_CASES)
    def test_samples_lie_inside_the_support(self, *case):
        """Every sampled value is finite and strictly inside its support."""
        boundedness, method, order, dim, _ = case
        _, _, samples = _student_t_case(*case)
        entry = _support_params(boundedness, method, order)
        self.assertEqual(samples.shape, (_CROSS_PRODUCT_NUM_DRAWS, dim))
        self.assertTrue(np.all(np.isfinite(samples)))
        if boundedness in {
            MetalogBoundedness.STRICTLY_LOWER_BOUND,
            MetalogBoundedness.BOUNDED,
        }:
            self.assertTrue(np.all(samples > entry.lower_bound))
        if boundedness in {
            MetalogBoundedness.STRICTLY_UPPER_BOUND,
            MetalogBoundedness.BOUNDED,
        }:
            self.assertTrue(np.all(samples < entry.upper_bound))

    @parameterized.named_parameters(*_STUDENT_T_CASES)
    def test_each_sampled_column_follows_its_marginal(self, *case):
        """A KS test doesn't reject any sampled column against its marginal."""
        boundedness, method, order, _, _ = case
        _, model, samples = _student_t_case(*case)
        for column, marginal in enumerate(model.marginals):
            with self.subTest(column=column):
                _assert_settings_match(
                    self, marginal, _support_params(boundedness, method, order)
                )
                pvalue = _ks_pvalue(samples[:, column], marginal)
                self.assertGreater(pvalue, _KS_ALPHA)

    @parameterized.named_parameters(*_STUDENT_T_CASES)
    def test_samples_keep_the_closed_form_kendall_tau(self, *case):
        """Each pair's sample tau is (2/pi) arcsin rho, which holds for any nu."""
        _, model, samples = _student_t_case(*case)
        correlation = np.asarray(model.correlation)
        for j, k in itertools.combinations(range(samples.shape[1]), 2):
            with self.subTest(pair=(j, k)):
                sample_tau = stats.kendalltau(samples[:, j], samples[:, k])
                np.testing.assert_allclose(
                    sample_tau.statistic,
                    2.0 / np.pi * np.arcsin(correlation[j, k]),
                    rtol=0,
                    atol=_STUDENT_T_TAU_TOLERANCE,
                )

    @parameterized.named_parameters(*_STUDENT_T_CASES)
    def test_logpdf_matches_scipy(self, *case):
        """The log density at interior points matches scipy's."""
        _, model, _ = _student_t_case(*case)
        rng = np.random.default_rng(_POINTS_SEED)
        uniforms = rng.uniform(
            _INTERIOR_LOW, _INTERIOR_HIGH, size=(_STUDENT_T_NUM_POINTS, case[3])
        )
        points = _to_variable_scale(model, uniforms)
        np.testing.assert_allclose(
            np.asarray(model.logpdf(points)),
            _student_t_logpdf_reference(model, points),
            rtol=0,
            atol=_STUDENT_T_LOGPDF_ATOL,
        )


class _StudentTConditionedCase(NamedTuple):
    """A boundedness type's Student-t model, condition, scenario and reference.

    Attributes:
        model: The fitted 3-variable Student-t copula.
        condition: The modes, lower and upper arrays.
        scenario: The conditioned scenario.
        expected: The value-scale reference of the same condition.
    """

    model: MetalogCopula
    condition: tuple
    scenario: object
    expected: _StudentTValueReference


@functools.cache
def _student_t_conditioned_case(boundedness):
    """Fit and condition one boundedness type's Student-t model, once.

    The columns are mapped into the type's support from the empirical beta
    conditioning tests' multivariate t rows, and fitted with Feasible
    METALOG_2 marginals and nu by profile likelihood. Column 0 is EQUAL at its
    marginal's 0.75 quantile; columns 1 and 2 are FREE.

    Args:
        boundedness: The boundedness type of every column.

    Returns:
        _StudentTConditionedCase: The case.
    """
    rows = _multivariate_t_rows(
        _CONDITIONING_DATA_SEED, _CONDITIONING_NUM_ROWS, len(_IDS)
    )
    data = _map_columns(rows, (boundedness,) * len(_IDS))
    entry = _support_params(boundedness, MetalogFitMethod.Feasible, TermOrder.METALOG_2)
    model = fit_copula(data, entry, list(_IDS), family=_STUDENT_T)
    equal_value = float(model.marginals[0].ppf(jnp.asarray(_EQUAL_LEVEL)))
    condition = _equal_condition([equal_value, np.nan, np.nan])
    return _StudentTConditionedCase(
        model=model,
        condition=condition,
        scenario=model.condition(*condition),
        expected=_StudentTValueReference(model, condition[0], condition[1]),
    )


class StudentTConditioningBoundednessTest(parameterized.TestCase):
    """An EQUAL condition on each boundedness type, against the reference.

    Every column of a case shares its boundedness type, so the type is
    conditioned (column 0 EQUAL) and queried (columns 1 and 2 FREE) at once.
    The tolerances are those of the Student-t EQUAL conditionals: cdf an
    absolute 1e-10, ppf a relative 1e-8 and logpdf an absolute 1e-8.
    """

    def _grid_points(self, case):
        """Return quantile-grid points, then the reference's interior quantiles.

        Args:
            case: The boundedness type's conditioned case.

        Returns:
            np.ndarray: Points on each variable's scale.
        """
        dim = len(_IDS)
        grid = _to_variable_scale(case.model, _probability_rows(_GRID_LEVELS, dim))
        inside = case.expected.ppf(_probability_rows(_INTERIOR_PROBABILITIES, dim))
        return np.concatenate([grid, inside])

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_samples_satisfy_the_condition(self, boundedness):
        """EQUAL repeats its value in every row, and every value is finite."""
        case = _student_t_conditioned_case(boundedness)
        samples = np.asarray(case.scenario.rvs(_rv_params(_CROSS_PRODUCT_NUM_DRAWS)))
        self.assertEqual(samples.shape, (_CROSS_PRODUCT_NUM_DRAWS, len(_IDS)))
        _assert_samples_satisfy(self, samples, *case.condition)

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_ppf_matches_the_reference(self, boundedness):
        """Each variable's conditional quantile, at p from 0.001 to 0.999."""
        case = _student_t_conditioned_case(boundedness)
        probabilities = _probability_rows(_PROBABILITIES, len(_IDS))
        _assert_quantiles_match(
            case.scenario.ppf(probabilities), case.expected.ppf(probabilities)
        )

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_cdf_matches_the_reference(self, boundedness):
        """Each variable's conditional CDF; column 0 steps at its value."""
        case = _student_t_conditioned_case(boundedness)
        points = self._grid_points(case)
        np.testing.assert_allclose(
            np.asarray(case.scenario.cdf(points)),
            case.expected.cdf(points),
            rtol=0,
            atol=_CONDITIONAL_CDF_ATOL,
        )

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_logpdf_matches_the_reference(self, boundedness):
        """The free columns' joint conditional log density."""
        case = _student_t_conditioned_case(boundedness)
        points = self._grid_points(case)
        np.testing.assert_allclose(
            np.asarray(case.scenario.logpdf(points)),
            case.expected.logpdf(points),
            rtol=0,
            atol=_CONDITIONAL_LOGPDF_ATOL,
        )


def _hdr_rv_params(size=_STREAM_NUM_DRAWS):
    """Return scenario 7's HDR sampling parameters.

    Args:
        size: The number of draws.

    Returns:
        MetalogRandomVariableParameters: ``HDRPRNGParameters(trial=1)``, whose
            ``variable`` coordinate the copula replaces by each variable's ID.
    """
    return MetalogRandomVariableParameters(
        prng_params=HDRPRNGParameters(trial=_HDR_FIRST_TRIAL), size=size
    )


def _hdr_stream(variable_id):
    """Return the HDR uniform stream of one variable ID, from its definition.

    Draw i is the public ``hdrprng`` at trial 1 + i with the ID as the HDR
    ``variable`` coordinate.

    Args:
        variable_id: The variable's stable ID.

    Returns:
        np.ndarray: The (1,000,) uniforms scenario 7's parameters give that ID.
    """

    def draw(trial):
        return hdrprng(HDRPRNGParameters(trial=trial, variable=variable_id))

    trials = _HDR_FIRST_TRIAL + jnp.arange(_STREAM_NUM_DRAWS)
    return np.asarray(jax.vmap(draw)(trials))


def _scenario_model(family):
    """Return scenario 1's model of one family, fitted once.

    Args:
        family: The copula family.

    Returns:
        MetalogCopula: The 3-variable model with IDs 101, 205 and 330.
    """
    fit_once = _student_t_scenario_fit if family == _STUDENT_T else _scenario_fit
    return fit_once()[1]


@functools.cache
def _reordered_fit(order, family):
    """Refit scenario 1's data with its columns in another order.

    Each column keeps its ID and its marginal entry, and nothing is added or
    removed, so the default row stream ID is the one scenario 1's model has.

    Args:
        order: The refit's columns, as indices into scenario 1's columns.
        family: The copula family.

    Returns:
        MetalogCopula: The refitted model; scenario 1's own for ``_AS_FITTED``.
    """
    if order == _AS_FITTED:
        return _scenario_model(family)
    columns = list(order)
    return fit_copula(
        _scenario_data()[:, columns],
        [_SCENARIO_ENTRIES[j] for j in columns],
        [_IDS[j] for j in columns],
        family=family,
    )


@functools.cache
def _extended_fit(family):
    """Refit scenario 1's data with a 4th variable, ID 400, added after the others.

    The empirical beta refit passes the row stream ID of scenario 1's model: the
    default would move to 401, and the row choices with it.

    Args:
        family: The copula family.

    Returns:
        MetalogCopula: The 4-variable model with IDs 101, 205, 330 and 400.
    """
    data = _scenario_data()
    noise = np.random.default_rng(_ADDED_COLUMN_SEED).standard_normal(len(data))
    row_stream_id = (
        None if family == _STUDENT_T else int(_scenario_model(family).row_stream_id)
    )
    return fit_copula(
        np.column_stack([data, data[:, -1] + noise]),
        [*_SCENARIO_ENTRIES, _ADDED_ENTRY],
        [*_IDS, _ADDED_ID],
        family=family,
        row_stream_id=row_stream_id,
    )


def _assert_hdr_draws_repeat(sampler):
    """Assert a sampler called twice with the HDR parameters gives one table.

    Args:
        sampler: ``rvs`` or ``copula_rvs`` of a model or a conditioned scenario.
    """
    first = np.asarray(sampler(_hdr_rv_params()))
    np.testing.assert_array_equal(np.isfinite(first), True)
    np.testing.assert_array_equal(np.asarray(sampler(_hdr_rv_params())), first)


def _assert_seed_batch_matches_each_seed(model):
    """Assert ``jax.vmap`` of ``rvs`` over 4 seeds is each seed sampled alone.

    Args:
        model: The fitted copula.
    """
    members = [
        MetalogRandomVariableParameters(
            prng_params=JaxUniformDistributionParameters(seed), size=_BATCH_NUM_DRAWS
        )
        for seed in _BATCH_SEEDS
    ]
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *members)
    batch = np.asarray(jax.vmap(model.rvs)(stacked))
    assert batch.shape == (len(_BATCH_SEEDS), _BATCH_NUM_DRAWS, model.dim)
    for seed, member, samples in zip(_BATCH_SEEDS, members, batch, strict=True):
        np.testing.assert_array_equal(
            samples, np.asarray(model.rvs(member)), err_msg=f"seed {seed}"
        )


def _assert_every_equal_scenario_ignores_the_source(model):
    """Assert an every-EQUAL scenario samples identically from HDR and jax.random.

    Such a scenario draws nothing from any stream, so both sources feed it the
    same uniforms, none, and must give the same samples.

    Args:
        model: The fitted copula.
    """
    medians = _to_variable_scale(model, np.full((1, model.dim), 0.5))[0]
    scenario = model.condition(
        np.full(model.dim, _EQUAL), medians, np.full(model.dim, np.inf)
    )
    from_hdr = np.asarray(scenario.rvs(_hdr_rv_params()))
    np.testing.assert_array_equal(from_hdr, np.tile(medians, (_STREAM_NUM_DRAWS, 1)))
    np.testing.assert_array_equal(
        from_hdr, np.asarray(scenario.rvs(_rv_params(_STREAM_NUM_DRAWS)))
    )


def _with_repeated_variable_id(saved):
    """Return a saved model edited so its second variable ID repeats the first.

    Args:
        saved: The model's ``dumps`` string.

    Returns:
        str: The edited JSON.
    """
    document = json.loads(saved)
    document["variable_ids"][1] = document["variable_ids"][0]
    return json.dumps(document)


def _with_negative_row_stream_id(saved):
    """Return a saved empirical beta model edited to hold row stream ID -1.

    Args:
        saved: The model's ``dumps`` string.

    Returns:
        str: The edited JSON.
    """
    document = json.loads(saved)
    document["parameters"]["row_stream_id"] = -1
    return json.dumps(document)


class StreamsScenarioTest(parameterized.TestCase):
    """Scenario 7, empirical beta: reproducible HDR streams."""

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's model once."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()

    @parameterized.named_parameters(*_SAMPLERS)
    def test_sampling_twice_gives_identical_draws(self, method):
        """The same HDR parameters give the same sample table."""
        _assert_hdr_draws_repeat(getattr(self.model, method))

    def test_conditioned_scenario_sampled_twice_gives_identical_draws(self):
        """Scenario 5's condition under HDR: one table, satisfying the condition."""
        condition = _scenario_condition(self.model, _SCENARIO_EQUAL_VALUE)
        scenario = self.model.condition(*condition)
        _assert_hdr_draws_repeat(scenario.rvs)
        samples = np.asarray(scenario.rvs(_hdr_rv_params()))
        _assert_samples_satisfy(self, samples, *condition)

    @parameterized.named_parameters(*_SAMPLERS)
    def test_added_variable_leaves_the_other_variables_samples_identical(self, method):
        """With the row stream ID kept, IDs 101, 205 and 330 sample as before.

        Each variable's sample depends on its own stream, the row choice and its
        own ranks and marginal, so an unchanged stream shows as an unchanged
        column.
        """
        extended = _extended_fit(CopulaFamily.EMPIRICAL_BETA)
        self.assertEqual(extended.variable_ids.tolist(), [*_IDS, _ADDED_ID])
        self.assertEqual(int(extended.row_stream_id), int(self.model.row_stream_id))
        np.testing.assert_array_equal(
            np.asarray(getattr(extended, method)(_hdr_rv_params()))[:, : len(_IDS)],
            np.asarray(getattr(self.model, method)(_hdr_rv_params())),
        )

    @parameterized.named_parameters(*_REORDERED_SAMPLERS)
    def test_reordered_refit_gives_the_samples_with_columns_reordered(
        self, order, method
    ):
        """Same IDs and row stream ID, columns reordered: the same samples."""
        reordered = _reordered_fit(order, CopulaFamily.EMPIRICAL_BETA)
        self.assertEqual(reordered.variable_ids.tolist(), [_IDS[j] for j in order])
        self.assertEqual(int(reordered.row_stream_id), int(self.model.row_stream_id))
        np.testing.assert_array_equal(
            np.asarray(getattr(reordered, method)(_hdr_rv_params())),
            np.asarray(getattr(self.model, method)(_hdr_rv_params()))[:, list(order)],
        )

    def test_every_equal_scenario_samples_identically_from_both_sources(self):
        """No stream is drawn, so HDR and jax.random give the same samples."""
        _assert_every_equal_scenario_ignores_the_source(self.model)

    def test_vmap_of_rvs_over_four_seeds_is_each_seed_alone(self):
        """A batch over 4 jax.random seeds is bit-for-bit the 4 seeds one at a time."""
        _assert_seed_batch_matches_each_seed(self.model)

    def test_file_with_a_repeated_variable_id_fails_to_load(self):
        """A saved file edited to repeat a variable ID is rejected."""
        edited = _with_repeated_variable_id(self.model.dumps())
        with self.assertRaisesRegex(ValueError, "variable_ids must be distinct"):
            MetalogCopula.loads(edited)

    def test_negative_row_stream_id_fails_the_load_and_the_fit_alike(self):
        """Row stream ID -1 gives one ValueError, from a saved file or from the fit."""
        with self.assertRaisesRegex(
            ValueError, "row_stream_id must be non-negative"
        ) as from_load:
            MetalogCopula.loads(_with_negative_row_stream_id(self.model.dumps()))
        with self.assertRaises(ValueError) as from_fit:
            fit_copula(self.data, _SCENARIO_ENTRIES, list(_IDS), row_stream_id=-1)
        self.assertEqual(str(from_fit.exception), str(from_load.exception))


class StudentTStreamsScenarioTest(parameterized.TestCase):
    """Scenario 7, Student-t: reproducible HDR streams.

    The t sampler's first variable is the t quantile of its uniform, mapped
    back by the t CDF, so the first copula-scale column of a model is its first
    variable's uniform stream. Fitting with each ID first in turn shows each
    ID's stream, whatever the order. A scenario conditioned on ``EQUAL`` values
    samples its free variables the same way from the conditional t, so its
    conditional ``cdf`` at its samples gives back the stream of its first free
    variable.
    """

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's data with the t family once."""
        super().setUpClass()
        cls.data, cls.model = _student_t_scenario_fit()

    @parameterized.named_parameters(*_SAMPLERS)
    def test_sampling_twice_gives_identical_draws(self, method):
        """The same HDR parameters give the same sample table."""
        _assert_hdr_draws_repeat(getattr(self.model, method))

    @parameterized.named_parameters(*_ORDERS)
    def test_first_variable_draws_the_stream_of_its_id(self, order):
        """Whichever variable is fitted first draws its ID's stream, trial 1 + i.

        The stream is the public ``hdrprng``'s, so a refit with the columns
        reordered leaves every variable's stream unchanged.
        """
        model = _reordered_fit(order, _STUDENT_T)
        self.assertEqual(model.variable_ids.tolist(), [_IDS[j] for j in order])
        np.testing.assert_allclose(
            np.asarray(model.copula_rvs(_hdr_rv_params()))[:, 0],
            _hdr_stream(_IDS[order[0]]),
            rtol=0,
            atol=_STREAM_ATOL,
        )

    def test_added_variable_leaves_the_first_variables_stream_unchanged(self):
        """With ID 400 added, ID 101 still draws the stream of 101."""
        extended = _extended_fit(_STUDENT_T)
        self.assertEqual(extended.variable_ids.tolist(), [*_IDS, _ADDED_ID])
        np.testing.assert_allclose(
            np.asarray(extended.copula_rvs(_hdr_rv_params()))[:, 0],
            _hdr_stream(_IDS[0]),
            rtol=0,
            atol=_STREAM_ATOL,
        )

    @parameterized.named_parameters(*_ORDERS)
    def test_conditioned_scenario_draws_the_stream_of_its_first_free_id(self, order):
        """ID 101 EQUAL at 14: the first free variable draws its ID's stream.

        Reordering moves which variable that is and where it sits; its stream
        stays the public ``hdrprng``'s, so the scenario's streams are unchanged.
        """
        model = _reordered_fit(order, _STUDENT_T)
        values = [_SCENARIO_EQUAL_VALUE if j == 0 else np.nan for j in order]
        condition = _equal_condition(values)
        scenario = model.condition(*condition)
        samples = scenario.rvs(_hdr_rv_params())
        _assert_samples_satisfy(self, np.asarray(samples), *condition)
        first_free = int(np.argmax(np.isnan(values)))
        np.testing.assert_allclose(
            np.asarray(scenario.cdf(samples))[:, first_free],
            _hdr_stream(_IDS[order[first_free]]),
            rtol=0,
            atol=_STREAM_ATOL,
        )

    def test_every_equal_scenario_samples_identically_from_both_sources(self):
        """No stream is drawn, so HDR and jax.random give the same samples."""
        _assert_every_equal_scenario_ignores_the_source(self.model)

    def test_vmap_of_rvs_over_four_seeds_is_each_seed_alone(self):
        """A batch over 4 jax.random seeds is bit-for-bit the 4 seeds one at a time."""
        _assert_seed_batch_matches_each_seed(self.model)

    def test_file_with_a_repeated_variable_id_fails_to_load(self):
        """A saved file edited to repeat a variable ID is rejected."""
        edited = _with_repeated_variable_id(self.model.dumps())
        with self.assertRaisesRegex(ValueError, "variable_ids must be distinct"):
            MetalogCopula.loads(edited)


def _datasets(seed, num_rows):
    """Draw 8 datasets of scenario 1's kind: multivariate t rows, mapped.

    Args:
        seed: The NumPy generator seed.
        num_rows: The number of rows n of each dataset.

    Returns:
        np.ndarray: The (8, num_rows, 3) mapped data.
    """
    rows = _multivariate_t_rows(seed, _NUM_DATASETS * num_rows, len(_IDS))
    mapped = _map_columns(rows, _SCENARIO_BOUNDEDNESS)
    return mapped.reshape(_NUM_DATASETS, num_rows, len(_IDS))


@functools.cache
def _batch_data():
    """Draw scenario 8's (8, 1000, 3) batch once.

    Returns:
        np.ndarray: The 8 datasets.
    """
    return _datasets(_DATASETS_SEED, _DATASET_NUM_ROWS)


def _fit_scenario_entries(data, family):
    """Fit one dataset, or a batch, with scenario 1's entries and IDs.

    Args:
        data: The (n, 3) or (B, n, 3) data.
        family: The copula family.

    Returns:
        MetalogCopula: The model, batched when the data is.
    """
    return fit_copula(data, _SCENARIO_ENTRIES, list(_IDS), family=family)


@functools.cache
def _batched_fit(family):
    """Fit scenario 8's batch in one call, once for each family.

    Args:
        family: The copula family.

    Returns:
        MetalogCopula: The batched model of 8 fits.
    """
    return _fit_scenario_entries(_batch_data(), family)


@functools.cache
def _individual_fits(family):
    """Fit each dataset of scenario 8's batch alone, once for each family.

    Args:
        family: The copula family.

    Returns:
        tuple[MetalogCopula, ...]: The 8 models, in the batch's order.
    """
    return tuple(_fit_scenario_entries(data, family) for data in _batch_data())


def _member(batched, index):
    """Return one fit of a batched model: every leaf at one index of its batch axis.

    Args:
        batched: The batched model.
        index: The fit's position in the batch.

    Returns:
        MetalogCopula: That fit, as a model of its own.
    """
    return jax.tree.map(lambda leaf: leaf[index], batched)


@contextlib.contextmanager
def _compilations():
    """Record what JAX compiles inside the block, from ``jax.log_compiles``.

    Yields:
        list[str]: The log message of each compilation, which names the
            compiled function and its argument shapes; complete when the block
            ends.
    """
    messages = []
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


def _takes_same_band_rows(message):
    """Tell whether a compilation's argument shapes hold the 1,010 rows.

    Args:
        message: One compilation's log message.

    Returns:
        bool: Whether an argument has an axis of ``_SAME_BAND_NUM_ROWS``.
    """
    return re.search(rf"[\[,]{_SAME_BAND_NUM_ROWS}[,\]]", message) is not None


@functools.cache
def _same_band_compilations(family):
    """Fit a batch of 1,000 rows, then record what a batch of 1,010 rows compiles.

    JAX's caches are cleared first, so the record doesn't depend on which
    tests ran before: the marginal quantile step is the same for both
    families, and would otherwise compile for the first one recorded only.

    Args:
        family: The copula family.

    Returns:
        tuple[str, ...]: The compilation messages of the second fit.
    """
    jax.clear_caches()
    _fit_scenario_entries(_batch_data(), family)
    same_band = _datasets(_SAME_BAND_DATASETS_SEED, _SAME_BAND_NUM_ROWS)
    with _compilations() as compiled:
        _fit_scenario_entries(same_band, family)
    return tuple(compiled)


def _with_one_nan(data):
    """Put one NaN in one dataset of a batch.

    Args:
        data: The (8, n, 3) batch, changed in place.
    """
    data[_FAILING_DATASET, _NAN_ROW, -1] = np.nan


def _with_one_constant_column(data):
    """Make column 1 of one dataset of a batch constant.

    Args:
        data: The (8, n, 3) batch, changed in place.
    """
    data[_FAILING_DATASET, :, _CONSTANT_COLUMN] = _CONSTANT_VALUE


def _shared_condition(family, batched):
    """Return one (3,) condition for every fit of the batch: scenario 5's.

    Args:
        family: The copula family.
        batched: The batched model.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Column 0 EQUAL at 14 and, for
            the empirical beta family, column 1 an INTERVAL above the first
            fit's 0.9 quantile; for the Student-t family, columns 1 and 2 FREE.
    """
    if family == _STUDENT_T:
        return _scenario_equal_condition()
    return _scenario_condition(_member(batched, 0), _SCENARIO_EQUAL_VALUE)


def _per_fit_conditions(family, batched):
    """Return an (8, 3) condition: one per fit, at that fit's marginal levels.

    Args:
        family: The copula family, which sets the patterns taken in turn.
        batched: The batched model.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The modes, lower and upper
            arrays ``condition`` takes, each of shape (8, 3).
    """
    patterns = itertools.cycle(_PER_FIT_PATTERNS[family])
    conditions = [
        _level_condition(_member(batched, b), next(patterns))
        for b in range(_NUM_DATASETS)
    ]
    modes, lower, upper = (np.stack(parts) for parts in zip(*conditions, strict=True))
    return modes, lower, upper


class BatchingScenarioTest(parameterized.TestCase):
    """Scenario 8: 8 datasets fitted in one call, both families."""

    @parameterized.named_parameters(*_FAMILIES)
    def test_each_slice_has_the_copula_parameters_of_its_own_fit(self, family):
        """Each slice's ranks, or correlation and nu, are its dataset's, bit for bit."""
        batched = _batched_fit(family)
        for b, alone in enumerate(_individual_fits(family)):
            for name in _COPULA_PARAMETERS[family]:
                np.testing.assert_array_equal(
                    getattr(batched, name)[b],
                    getattr(alone, name),
                    err_msg=f"{name} of dataset {b}",
                )

    @parameterized.named_parameters(*_FAMILIES)
    def test_each_slice_has_the_marginal_coefficients_of_its_own_fit(self, family):
        """Each slice's coefficients are within 1e-7 of the largest coefficient."""
        batched = _batched_fit(family)
        for b, alone in enumerate(_individual_fits(family)):
            for j, expected in enumerate(alone.marginals):
                scale = float(jnp.max(jnp.abs(expected.a)))
                np.testing.assert_allclose(
                    batched.marginals[j].a[b],
                    expected.a,
                    rtol=0,
                    atol=_COEFFICIENT_RELATIVE_TOLERANCE * scale,
                    err_msg=f"column {j} of dataset {b}",
                )

    @parameterized.named_parameters(*_FAMILIES)
    def test_new_row_count_in_the_band_compiles_no_copula_kernel(self, family):
        """A batch of 1,010 rows after one of 1,000 compiles no copula kernel.

        The copula's kernels (ranks, tau-b, the profile likelihood) read the
        rows padded to 1,024, so the fit at n = 1,000 compiled them. What may
        compile takes an array of the unpadded 1,010 rows: the marginal
        quantile step, and the steps on the data before it is padded.
        """
        compiled = _same_band_compilations(family)
        reads_padded_rows = [m for m in compiled if not _takes_same_band_rows(m)]
        self.assertEqual(reads_padded_rows, [])

    @parameterized.named_parameters(*_FAMILIES)
    def test_new_row_count_compiles_the_marginal_quantile_step(self, family):
        """Each column's quantile step does compile for the new n."""
        compiled = _same_band_compilations(family)
        quantile_steps = [
            m for m in compiled if _QUANTILE_STEP.search(m) and _takes_same_band_rows(m)
        ]
        self.assertNotEmpty(quantile_steps)

    @parameterized.named_parameters(
        (f"{family_name}_{case_name}", family, spoil, message)
        for family_name, family in _FAMILIES
        for case_name, spoil, message in (
            ("one_nan", _with_one_nan, "finite"),
            (
                "one_constant_column",
                _with_one_constant_column,
                rf"column {_CONSTANT_COLUMN}\b",
            ),
        )
    )
    def test_one_bad_dataset_fails_the_batch_with_its_own_error(
        self, family, spoil, message
    ):
        """The batch raises what the bad dataset raises alone, and returns no model.

        A constant column's error names the column, for both families.
        """
        data = _batch_data().copy()
        spoil(data)
        with self.assertRaisesRegex(ValueError, message) as alone:
            _fit_scenario_entries(data[_FAILING_DATASET], family)
        with self.assertRaisesRegex(ValueError, message) as in_batch:
            _fit_scenario_entries(data, family)
        # checkify.JaxRuntimeError is a ValueError too, so compare the exact
        # types: the batch raises the plain ValueError the dataset raises alone
        self.assertIs(type(in_batch.exception), type(alone.exception))

    @parameterized.named_parameters(*_CONDITION_SHAPES)
    def test_condition_on_the_batch_matches_each_fit_conditioned_alone(
        self, family, per_fit
    ):
        """One (3,) condition, or an (8, 3) array of them, conditions all 8 fits.

        Each slice of the batched scenario is held to that fit of the batch,
        conditioned alone on its own condition: ``ppf`` and ``rvs`` within the
        relative 1e-8 of a batch of conditions, and every sample satisfying the
        condition. The batched scenario's leaves carry the batch axis, so it's
        used through jax.vmap.
        """
        batched = _batched_fit(family)
        make_condition = _per_fit_conditions if per_fit else _shared_condition
        condition = make_condition(family, batched)
        probabilities = jnp.asarray(
            _probability_rows(_INTERIOR_PROBABILITIES, len(_IDS))
        )
        rv_params = _rv_params(_BATCH_NUM_DRAWS)

        scenario = batched.condition(*condition)
        quantiles = jax.vmap(lambda one: one.ppf(probabilities))(scenario)
        samples = jax.vmap(lambda one: one.rvs(rv_params))(scenario)

        each_fit = (
            np.broadcast_to(part, (_NUM_DATASETS, len(_IDS))) for part in condition
        )
        for b, own in enumerate(zip(*each_fit, strict=True)):
            alone = _member(batched, b).condition(*own)
            message = f"dataset {b}"
            _assert_quantiles_match(quantiles[b], alone.ppf(probabilities), message)
            _assert_quantiles_match(samples[b], alone.rvs(rv_params), message)
            _assert_samples_satisfy(self, np.asarray(samples[b]), *own)


# The samples view. A pair grid shows from 2 to 8 variables, so the wide model
# has 12; its IDs differ from the column positions, so a label built from the
# wrong one of the two fails. 500 rows keep its two fits cheap.
_SAMPLES = CopulaPlotOptions.SAMPLES
_WIDE_DIM = 12
_WIDE_IDS = tuple(1_000 + 7 * position for position in range(_WIDE_DIM))
_WIDE_NUM_ROWS = 500
_WIDE_DATA_SEED = 20261218
_SELECTED_VARIABLES = (0, 3, 7)

# The sampling method whose output each scale plots
_PLOT_SCALES = (
    ("data_scale", CopulaPlotScale.DATA, "rvs"),
    ("copula_scale", CopulaPlotScale.COPULA, "copula_rvs"),
)
_SAMPLER_OF_SCALE = {scale: sampler for _, scale, sampler in _PLOT_SCALES}
_DEFAULT_SETTINGS = "default_settings"
_HDR_SETTINGS = "hdr_settings"
_SAMPLES_CASES = tuple(
    (f"{family_name}_{scale_name}_{settings}", family, scale, settings)
    for family_name, family in _FAMILIES
    for scale_name, scale, _ in _PLOT_SCALES
    for settings in (_DEFAULT_SETTINGS, _HDR_SETTINGS)
)
_COPULA_SCALE_CASES = tuple(
    case for case in _SAMPLES_CASES if case[2] == CopulaPlotScale.COPULA
)

# Two axes share a row or a column when their domains start at the same place;
# the starts are compared after rounding to 9 decimals, far finer than the gap
# between two panels of a grid of at most 8 and coarser than float rounding.
_DOMAIN_DECIMALS = 9
_WHOLE_DOMAIN = (0.0, 1.0)
_POINT_TRACES = (go.Scatter, go.Scattergl)

# What a plain Python process runs for the no-display scenario: it takes the
# family's name as its one argument, fits 200 rows of 3 related normal columns
# with 5-term unbounded marginals, and prints one line of JSON.
_NO_DISPLAY_SCRIPT = """
import json
import sys

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

pio.renderers.default = None

from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.copula.enums import CopulaFamily, CopulaPlotOptions
from metalog_jax.copula.fit import fit_copula

rows = np.random.default_rng(20261219).standard_normal((200, 3))
rows[:, 1:] += rows[:, :1]
entry = MetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    method=MetalogFitMethod.Feasible,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=5,
)
model = fit_copula(rows, [entry] * 3, [101, 205, 330], family=CopulaFamily[sys.argv[1]])
figure = model.plot(CopulaPlotOptions.SAMPLES)
report = {
    "renderer": pio.renderers.default,
    "returned_a_figure": isinstance(figure, go.Figure),
}
print(json.dumps(report))
"""
# Plotly stores "no default renderer" as the empty string.
_NO_RENDERER = ""


@functools.cache
def _wide_data():
    """Draw the 12-variable model's data once.

    Returns:
        np.ndarray: The (500, 12) rows, on the real line.
    """
    return _multivariate_t_rows(_WIDE_DATA_SEED, _WIDE_NUM_ROWS, _WIDE_DIM)


@functools.cache
def _wide_model(family):
    """Fit the 12-variable model of one family once.

    Args:
        family: The copula family.

    Returns:
        MetalogCopula: A model of 12 unbounded variables with _WIDE_IDS.
    """
    rows = _wide_data()
    entry = _support_params(
        MetalogBoundedness.UNBOUNDED, MetalogFitMethod.Feasible, TermOrder.METALOG_2
    )
    return fit_copula(rows, [entry] * _WIDE_DIM, list(_WIDE_IDS), family=family)


def _default_plot_settings():
    """Return the sampling settings the samples view uses when given none.

    Returns:
        MetalogRandomVariableParameters: The jax.random source with the
            documented seed 0, and the documented size 2,000.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=_PlotSampling.SEED.value),
        size=_PlotSampling.SAMPLE_SIZE.value,
    )


def _plot_settings(settings):
    """Return what a named case passes to ``plot`` and to the sampling method.

    Args:
        settings: _DEFAULT_SETTINGS or _HDR_SETTINGS.

    Returns:
        tuple: The ``rv_params`` given to ``plot`` (None for the defaults) and
            the equal settings given to the sampling method.
    """
    if settings == _DEFAULT_SETTINGS:
        return None, _default_plot_settings()
    return _hdr_rv_params(), _hdr_rv_params()


@functools.cache
def _samples_figure(family, scale, settings):
    """Plot the samples of scenario 1's model once per case.

    Args:
        family: The copula family.
        scale: The scale the samples are plotted on.
        settings: _DEFAULT_SETTINGS or _HDR_SETTINGS.

    Returns:
        go.Figure: The figure ``plot`` returned.
    """
    rv_params, _ = _plot_settings(settings)
    return _scenario_model(family).plot(_SAMPLES, scale=scale, rv_params=rv_params)


def _sampled(model, scale, settings):
    """Return what the model's own sampling method gives for a case.

    Args:
        model: The fitted model.
        scale: The scale, which picks ``rvs`` or ``copula_rvs``.
        settings: _DEFAULT_SETTINGS or _HDR_SETTINGS.

    Returns:
        np.ndarray: The (size, d) samples, every column of the model.
    """
    _, sampler_settings = _plot_settings(settings)
    return np.asarray(getattr(model, _SAMPLER_OF_SCALE[scale])(sampler_settings))


def _layout_axis(figure, trace, letter):
    """Return the layout axis a trace is drawn on.

    Args:
        figure: The figure that holds the trace.
        trace: A trace with cartesian axes.
        letter: "x" for its horizontal axis, "y" for its vertical one.

    Returns:
        The layout's axis object: ``xaxis`` for the reference "x" (or none),
            ``xaxis2`` for "x2", and so on.
    """
    reference = getattr(trace, f"{letter}axis") or letter
    return figure.layout[f"{letter}axis{reference[1:]}"]


def _domain_start(axis):
    """Return where an axis starts on the figure, rounded for comparison.

    Args:
        axis: A layout axis.

    Returns:
        float: The start of its domain, 0 for an axis that spans the figure.
    """
    return round((axis.domain or _WHOLE_DOMAIN)[0], _DOMAIN_DECIMALS)


def _panels(figure):
    """Group a pair grid's traces by the panel they are drawn in.

    Columns are numbered from the left and rows from the top, by where each
    trace's axes sit on the figure, so this relies on the panels' places only,
    not on the order or the names of the traces.

    Args:
        figure: A pair-grid figure.

    Returns:
        dict: The traces of each panel that has any, by (row, column).
    """
    placed = [
        (
            trace,
            _domain_start(_layout_axis(figure, trace, "x")),
            _domain_start(_layout_axis(figure, trace, "y")),
        )
        for trace in figure.data
    ]
    lefts = sorted({left for _, left, _ in placed})
    bottoms = sorted({bottom for _, _, bottom in placed}, reverse=True)
    panels = collections.defaultdict(list)
    for trace, left, bottom in placed:
        panels[bottoms.index(bottom), lefts.index(left)].append(trace)
    return dict(panels)


def _pair_panels(figure):
    """Return the traces of each panel off the diagonal.

    Args:
        figure: A pair-grid figure.

    Returns:
        dict: The traces of each off-diagonal panel, by (row, column).
    """
    return {
        (row, column): traces
        for (row, column), traces in _panels(figure).items()
        if row != column
    }


def _diagonal_panels(figure):
    """Return the traces of each diagonal panel.

    Args:
        figure: A pair-grid figure.

    Returns:
        dict: The traces of each diagonal panel, by its position.
    """
    return {
        row: traces
        for (row, column), traces in _panels(figure).items()
        if row == column
    }


def _below_diagonal(size):
    """Return the places of the pair panels of a grid.

    Args:
        size: The number of plotted variables.

    Returns:
        list: Every (row, column) with the column before the row.
    """
    return [(row, column) for row in range(size) for column in range(row)]


def _assert_points_are(test_case, figure, samples):
    """Assert a figure's pair panels plot the given columns, bit for bit.

    Panel (r, c) must hold one series of points, with column c on its
    horizontal axis and column r on its vertical axis.

    Args:
        test_case: The running test case.
        figure: A samples figure drawn without data.
        samples: The (size, k) plotted columns, in plotted order.
    """
    pair_panels = _pair_panels(figure)
    test_case.assertCountEqual(pair_panels, _below_diagonal(samples.shape[1]))
    for (row, column), traces in pair_panels.items():
        panel = f"panel ({row}, {column})"
        test_case.assertLen(traces, 1, panel)
        test_case.assertIsInstance(traces[0], _POINT_TRACES, panel)
        np.testing.assert_array_equal(traces[0].x, samples[:, column], err_msg=panel)
        np.testing.assert_array_equal(traces[0].y, samples[:, row], err_msg=panel)


def _default_label(model, position):
    """Return the default label of one of a model's variables.

    Args:
        model: The fitted model.
        position: The variable's column position.

    Returns:
        str: The label, in the form ``column 3 (ID 1021)``.
    """
    return f"column {position} (ID {int(model.variable_ids[position])})"


class SamplesViewScenarioTest(parameterized.TestCase):
    """Scenarios 9 and 10: the samples of scenario 1's model, both families."""

    @parameterized.named_parameters(*_FAMILIES)
    def test_one_call_shows_the_figure_once_and_returns_it(self, family):
        """``plot(SAMPLES)`` shows a Plotly figure once and returns that figure."""
        model = _scenario_model(family)

        with mock.patch.object(go.Figure, "show", autospec=True) as show:
            figure = model.plot(CopulaPlotOptions.SAMPLES)

        self.assertIsInstance(figure, go.Figure)
        show.assert_called_once_with(figure)

    @parameterized.named_parameters(*_FAMILIES)
    def test_figure_has_three_pair_panels_below_three_diagonal_panels(self, family):
        """Each diagonal panel has a histogram and a curve; nothing sits above."""
        figure = _samples_figure(family, CopulaPlotScale.DATA, _DEFAULT_SETTINGS)

        self.assertCountEqual(_pair_panels(figure), _below_diagonal(len(_IDS)))
        diagonal_panels = _diagonal_panels(figure)
        self.assertCountEqual(diagonal_panels, range(len(_IDS)))
        for position, traces in diagonal_panels.items():
            panel = f"diagonal panel {position}"
            self.assertLen(traces, 2, panel)
            self.assertLen(
                [trace for trace in traces if isinstance(trace, go.Histogram)],
                1,
                panel,
            )
            self.assertLen(
                [trace for trace in traces if isinstance(trace, _POINT_TRACES)],
                1,
                panel,
            )

    @parameterized.named_parameters(*_SAMPLES_CASES)
    def test_points_are_the_sampling_methods_output(self, family, scale, settings):
        """The points are ``rvs``, or ``copula_rvs``, for the same settings."""
        figure = _samples_figure(family, scale, settings)

        expected = _sampled(_scenario_model(family), scale, settings)
        _assert_points_are(self, figure, expected)

    @parameterized.named_parameters(*_COPULA_SCALE_CASES)
    def test_copula_scale_points_lie_in_the_unit_square(self, family, scale, settings):
        """Every plotted coordinate on the copula scale is in [0, 1]."""
        figure = _samples_figure(family, scale, settings)

        pair_panels = _pair_panels(figure)
        self.assertCountEqual(pair_panels, _below_diagonal(len(_IDS)))
        for traces in pair_panels.values():
            for trace in traces:
                for coordinates in (np.asarray(trace.x), np.asarray(trace.y)):
                    self.assertTrue(np.all((coordinates >= 0.0) & (coordinates <= 1.0)))

    @parameterized.named_parameters(*_SAMPLES_CASES)
    def test_each_histogram_holds_its_variables_samples_as_a_density(
        self, family, scale, settings
    ):
        """Diagonal panel i's histogram holds column i's samples, as a density."""
        figure = _samples_figure(family, scale, settings)

        expected = _sampled(_scenario_model(family), scale, settings)
        diagonal_panels = _diagonal_panels(figure)
        self.assertCountEqual(diagonal_panels, range(len(_IDS)))
        for position, traces in diagonal_panels.items():
            panel = f"diagonal panel {position}"
            histograms = [trace for trace in traces if isinstance(trace, go.Histogram)]
            self.assertLen(histograms, 1, panel)
            np.testing.assert_array_equal(
                histograms[0].x, expected[:, position], err_msg=panel
            )
            self.assertEqual(histograms[0].histnorm, "probability density", panel)

    @parameterized.named_parameters(*_FAMILIES)
    def test_second_call_returns_an_equal_figure(self, family):
        """Two calls with the same arguments give figures with an equal dictionary."""
        model = _scenario_model(family)

        first = model.plot(CopulaPlotOptions.SAMPLES)
        second = model.plot(CopulaPlotOptions.SAMPLES)

        self.assertIsNot(first, second)
        np.testing.assert_equal(second.to_dict(), first.to_dict())


class SamplesViewSelectionScenarioTest(parameterized.TestCase):
    """Scenario 11: a 12-variable model, all of it and three of its columns."""

    @parameterized.named_parameters(*_FAMILIES)
    def test_twelve_variables_fail_stating_the_limit_and_display_nothing(self, family):
        """The error states the limit, how to choose variables and the other view."""
        model = _wide_model(family)

        with (
            mock.patch.object(go.Figure, "show", autospec=True) as show,
            self.assertRaises(ValueError) as caught,
        ):
            model.plot(CopulaPlotOptions.SAMPLES)

        message = str(caught.exception)
        self.assertNotIsInstance(caught.exception, NotImplementedError)
        self.assertIn(f"to {_PlotPairGrid.MAX_PAIR_VARIABLES.value} variables", message)
        self.assertIn(f"got {_WIDE_DIM}", message)
        self.assertIn("choose them with variables", message)
        self.assertIn("CopulaPlotOptions.DEPENDENCE", message)
        show.assert_not_called()

    @parameterized.named_parameters(*_FAMILIES)
    def test_selection_shows_the_chosen_columns_in_order(self, family):
        """Panel (r, c) plots the c-th chosen column against the r-th."""
        model = _wide_model(family)

        figure = model.plot(CopulaPlotOptions.SAMPLES, variables=_SELECTED_VARIABLES)

        expected = _sampled(model, CopulaPlotScale.DATA, _DEFAULT_SETTINGS)
        _assert_points_are(self, figure, expected[:, list(_SELECTED_VARIABLES)])

    @parameterized.named_parameters(*_FAMILIES)
    def test_selection_is_labelled_by_column_position_and_variable_id(self, family):
        """Every axis that shows a variable is titled ``column 3 (ID 1021)``."""
        model = _wide_model(family)
        labels = [_default_label(model, position) for position in _SELECTED_VARIABLES]

        figure = model.plot(CopulaPlotOptions.SAMPLES, variables=_SELECTED_VARIABLES)

        pair_panels = _pair_panels(figure)
        self.assertCountEqual(pair_panels, _below_diagonal(len(labels)))
        for (row, column), traces in pair_panels.items():
            panel = f"panel ({row}, {column})"
            horizontal = _layout_axis(figure, traces[0], "x")
            vertical = _layout_axis(figure, traces[0], "y")
            self.assertEqual(horizontal.title.text, labels[column], panel)
            self.assertEqual(vertical.title.text, labels[row], panel)
        diagonal_panels = _diagonal_panels(figure)
        self.assertCountEqual(diagonal_panels, range(len(labels)))
        for position, traces in diagonal_panels.items():
            horizontal = _layout_axis(figure, traces[0], "x")
            self.assertEqual(
                horizontal.title.text, labels[position], f"diagonal panel {position}"
            )


class SamplesViewWithoutDisplayScenarioTest(parameterized.TestCase):
    """Scenario 12: a plain Python process with no default renderer."""

    @parameterized.named_parameters(*_FAMILIES)
    def test_plain_process_with_no_renderer_gets_the_figure_back(self, family):
        """The child sets no default renderer, plots, and reports the figure."""
        result = subprocess.run(
            [sys.executable, "-c", _NO_DISPLAY_SCRIPT, family.name],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(report, {"renderer": _NO_RENDERER, "returned_a_figure": True})


# The density, cumulative and survival views of scenario 1's model. Each case is
# a family, a scale and a view; the figure of a case is drawn once.
_PDF = CopulaPlotOptions.PDF
_CDF = CopulaPlotOptions.CDF
_SF = CopulaPlotOptions.SF
_EXACT_VIEWS = (("density", _PDF), ("cumulative", _CDF), ("survival", _SF))
_EXACT_CASES = tuple(
    (f"{family_name}_{scale_name}_{view_name}", family, scale, view)
    for family_name, family in _FAMILIES
    for scale_name, scale, _ in _PLOT_SCALES
    for view_name, view in _EXACT_VIEWS
)
_DENSITY_CASES = tuple(case for case in _EXACT_CASES if case[3] == _PDF)
_PROBABILITY_CASES = tuple(case for case in _EXACT_CASES if case[3] != _PDF)
_CUMULATIVE_CASES = tuple(case for case in _EXACT_CASES if case[3] == _CDF)
_OWN_SCALE_CASES = tuple(
    case for case in _EXACT_CASES if case[2] == CopulaPlotScale.DATA
)
_STUDENT_T_PROBABILITY_CASES = tuple(
    case for case in _PROBABILITY_CASES if case[1] == _STUDENT_T
)

# What a single metalog's plot takes: its three plot types, which the copula's
# plot accepts as the views of the same names.
_METALOG_OPTIONS = tuple(
    (option.name.lower(), option)
    for option in (
        MetalogPlotOptions.PDF,
        MetalogPlotOptions.CDF,
        MetalogPlotOptions.SF,
    )
)
_METALOG_CASES = tuple(
    (f"{family_name}_{option_name}", family, option)
    for family_name, family in _FAMILIES
    for option_name, option in _METALOG_OPTIONS
)

# Every panel covers its variables from the 0.001 to the 0.999 quantile: the
# window. A pair panel has `resolution` cells along each axis between grid
# lines equally spaced in probability across the window.
_WINDOW = (0.001, 0.999)
_DEFAULT_RESOLUTION = _PlotResolution.RESOLUTION.value
_FINE_RESOLUTION = 64
_TOO_COARSE_RESOLUTION = 4

# Each variable's support on its own scale, as _SCENARIO_ENTRIES sets it.
_SCENARIO_SUPPORTS = ((0.0, np.inf), (0.0, 1.0), (-np.inf, np.inf))

# A grid line read from a figure against the same probability, or against the
# marginal's own quantile of it: relative and absolute 1e-12. Both are the same
# float64 formula, which a different compiled program may round differently in
# the last few bits (about 1e-16 relative), while a line placed at another
# probability is off by 0.998 / 128 or more on the copula scale.
_GRID_LINE_TOLERANCE = 1e-12

# A pair panel's cumulative or survival value against an independent
# reference: absolute 1e-10 for the empirical beta family, whose pair margin is
# a mean of products of two beta CDFs, each good to a few rounding errors; and
# absolute 1e-9 for the Student-t family, whose pair margin the library
# integrates numerically. The same number is how far a cumulative value may
# fall below its neighbour, or a survival value rise above it.
_PAIR_ATOL = {CopulaFamily.EMPIRICAL_BETA: 1e-10, _STUDENT_T: 1e-9}

# A cumulative pair panel against the model's own joint CDF with the third
# coordinate above its support: absolute 1e-10 for the empirical beta family,
# whose joint CDF is exact to rounding; absolute 1e-4 for the Student-t family,
# the accuracy of its joint CDF's numerical integration over three variables,
# which is the looser of the two sides compared.
_MODEL_CDF_ATOL = {CopulaFamily.EMPIRICAL_BETA: 1e-10, _STUDENT_T: 1e-4}

# A density cell's probability (its value times its area) against the
# reference's cell: absolute 1e-8. A cell is a difference of four cumulative
# values, each within the family's tolerance above, and a cell computed below 0
# is drawn as 0.
_CELL_ATOL = 1e-8

# The cells of a density panel summed, against the pair's probability of the
# window from the reference at the window's four corners: absolute 1e-6. The
# sum of the 1,024 cells telescopes to those corners, so it carries the
# corners' error and the cells floored at 0, not 1,024 cell errors.
_WINDOW_ATOL = 1e-6

# A dependence cell against its reference: absolute 1e-12. Both sides are one
# closed-form expression of exact counts or of a stored correlation, so they
# differ by a few rounding errors of numbers no larger than 1.
_TAU_ATOL = 1e-12

# The fixed phrases a dependence figure's title holds or leaves out.
_RANK_CORRELATION_PHRASE = "tau-b of the fitted data's ranks"
_SCALE_PHRASES = ("variables' own scales", "copula scale")

# What a single metalog's plot draws against its quantiles at probabilities p.
_CURVE_HEIGHTS = {
    _PDF: lambda marginal, p: np.asarray(marginal.pdf(p)),
    _CDF: lambda _, p: p,
    _SF: lambda _, p: 1 - p,
}


class _PairReference(NamedTuple):
    """Reference pair margins of scenario 1's model at the default grid lines.

    Attributes:
        cumulative: The (3, 3, 33, 33) cumulative probabilities: entry
            [i, j, a, b] is the pair of variables i and j at variable i's grid
            line a and variable j's grid line b.
        survival: The probabilities that both variables exceed those lines,
            in the same layout.
        error: The reference's own estimate of its absolute error, in the same
            layout; 0 for a closed form.
    """

    cumulative: np.ndarray
    survival: np.ndarray
    error: np.ndarray


def _plot_as_a_single_metalog(subject, plot_option):
    """Plot anything that plots as a single metalog does, with the same call.

    Args:
        subject: A fitted metalog, or a joint model.
        plot_option: A ``MetalogPlotOptions`` member.

    Returns:
        The figure the subject's ``plot`` returned.
    """
    return subject.plot(plot_option)


def _grid_probabilities(resolution):
    """Return the grid lines of a resolution, as probabilities.

    Args:
        resolution: The number of cells G along each axis.

    Returns:
        np.ndarray: The G + 1 probabilities 0.001 + g * 0.998 / G.
    """
    low, high = _WINDOW
    return low + np.arange(resolution + 1) * (high - low) / resolution


def _grid_lines(model, scale, resolution):
    """Return each variable's grid lines on the scale a figure is drawn on.

    Args:
        model: The fitted model.
        scale: The scale of the figure.
        resolution: The number of cells G along each axis.

    Returns:
        np.ndarray: The (d, G + 1) lines: the probabilities on the copula
            scale, and each marginal's own quantiles of them otherwise.
    """
    probabilities = _grid_probabilities(resolution)
    if scale == CopulaPlotScale.COPULA:
        return np.tile(probabilities, (len(model.marginals), 1))
    return np.stack(
        [np.asarray(marginal.ppf(probabilities)) for marginal in model.marginals]
    )


@functools.cache
def _exact_figure(family, scale, view):
    """Plot one exact view of scenario 1's model once per case.

    Args:
        family: The copula family.
        scale: The scale the view is drawn on.
        view: The density, cumulative or survival plot type.

    Returns:
        go.Figure: The figure ``plot`` returned, at the default resolution.
    """
    return _scenario_model(family).plot(view, scale=scale)


def _pair_traces(test_case, figure, size):
    """Return the one trace of each pair panel of an exact view.

    Args:
        test_case: The running test case.
        figure: A density, cumulative or survival figure.
        size: The number of plotted variables.

    Returns:
        dict: The trace of each panel below the diagonal, by (row, column).
    """
    pair_panels = _pair_panels(figure)
    test_case.assertCountEqual(pair_panels, _below_diagonal(size))
    for place, traces in pair_panels.items():
        test_case.assertLen(traces, 1, f"panel {place}")
    return {place: traces[0] for place, traces in pair_panels.items()}


def _values(trace):
    """Return the numbers a pair panel's trace maps to color.

    Args:
        trace: A heat map or a contour trace.

    Returns:
        np.ndarray: Its ``z``: entry [a, b] belongs to ``y[a]`` and ``x[b]``.
    """
    return np.asarray(trace.z, dtype=np.float64)


def _cell_probabilities(heat_map):
    """Return each cell's probability from a density panel.

    Args:
        heat_map: A density panel's trace: average densities between its
            cell edges ``x`` and ``y``.

    Returns:
        np.ndarray: Each cell's density times its area, in the layout of ``z``.
    """
    heights = np.diff(np.asarray(heat_map.y, dtype=np.float64))
    widths = np.diff(np.asarray(heat_map.x, dtype=np.float64))
    return _values(heat_map) * np.outer(heights, widths)


def _closed_form(points, rho, df):
    """Evaluate the bivariate t copula's CDF by the Dunnett-Sobel closed form.

    Args:
        points: The (m, 2) copula-scale points.
        rho: The pair's correlation.
        df: The degrees of freedom, a whole number.

    Returns:
        tuple: The (m,) CDF values, and zeros as their error estimate.
    """
    values = reference.bivariate_t_copula_cdf(points, rho, int(df))
    return values, np.zeros_like(values)


def _double_integral(points, rho, df):
    """Evaluate the bivariate t copula's CDF by ``scipy.integrate.dblquad``.

    Args:
        points: The (m, 2) copula-scale points.
        rho: The pair's correlation.
        df: The degrees of freedom.

    Returns:
        tuple: The (m,) CDF values and the quadrature's error estimates.
    """
    return reference.bivariate_t_copula_cdf_quad(points, rho, df)


@functools.cache
def _student_t_pair_reference(evaluate):
    """Evaluate the Student-t model's pair margins once per reference method.

    A pair of a t copula's variables is the bivariate t copula of their stored
    correlation and the model's degrees of freedom. That copula is unchanged
    when both variables are reflected, so the probability that both exceed
    (u, v) is its CDF at (1 - u, 1 - v).

    Args:
        evaluate: _closed_form or _double_integral.

    Returns:
        _PairReference: The values for each pair below the diagonal, row
            variable first; the other entries are NaN.
    """
    model = _scenario_model(_STUDENT_T)
    correlation = np.asarray(model.correlation)
    lines = _grid_probabilities(_DEFAULT_RESOLUTION)
    grid = (lines.size, lines.size)
    points = np.stack(np.meshgrid(lines, lines, indexing="ij"), axis=-1).reshape(-1, 2)
    result = _PairReference(
        *(np.full((*correlation.shape, *grid), np.nan) for _ in _PairReference._fields)
    )
    for pair in _below_diagonal(len(_IDS)):
        lower, lower_error = evaluate(points, correlation[pair], float(model.df))
        upper, upper_error = evaluate(1.0 - points, correlation[pair], float(model.df))
        result.cumulative[pair] = lower.reshape(grid)
        result.survival[pair] = upper.reshape(grid)
        result.error[pair] = np.maximum(lower_error, upper_error).reshape(grid)
    return result


@functools.cache
def _pair_reference(family):
    """Evaluate the pair margins of scenario 1's model of one family once.

    Args:
        family: The copula family.

    Returns:
        _PairReference: For the Student-t family, the double integral of each
            pair's density. For the empirical beta family, the mean over the
            data's rows of products of two beta CDFs, from the data's own
            average ranks.
    """
    if family == _STUDENT_T:
        return _student_t_pair_reference(_double_integral)
    ranks = stats.rankdata(_scenario_data(), axis=0)
    cumulative, survival = reference.empirical_beta_pair_grid(
        ranks, _grid_probabilities(_DEFAULT_RESOLUTION)
    )
    return _PairReference(cumulative, survival, np.zeros_like(cumulative))


def _reference_values(expected, view):
    """Return a reference's values for the cumulative or the survival view.

    Args:
        expected: The reference pair margins.
        view: The cumulative or the survival plot type.

    Returns:
        np.ndarray: The survival probabilities for the survival view and the
            cumulative ones otherwise.
    """
    return expected.survival if view == _SF else expected.cumulative


def _window_probability(cumulative):
    """Return a pair's probability of the window from its cumulative values.

    Args:
        cumulative: The (G + 1, G + 1) cumulative probabilities at the grid
            lines, whose first and last lines are the window's ends.

    Returns:
        float: The probability of the window, by inclusion-exclusion at its
            four corners.
    """
    return cumulative[-1, -1] - cumulative[0, -1] - cumulative[-1, 0] + cumulative[0, 0]


def _model_pair_cdf(model, scale, place, trace):
    """Evaluate the model's joint CDF where a pair panel plots its values.

    The panel's two variables take the panel's own coordinates, and every
    other variable is above its support, so it's unrestricted: infinity on the
    variables' own scales and 1 on the copula scale.

    Args:
        model: The fitted 3-variable model.
        scale: The scale of the figure, which picks ``cdf`` or ``copula_cdf``.
        place: The panel's (row, column).
        trace: The panel's trace.

    Returns:
        np.ndarray: The joint CDF in the layout of the trace's ``z``.
    """
    row, column = place
    on_copula_scale = scale == CopulaPlotScale.COPULA
    horizontal, vertical = np.meshgrid(trace.x, trace.y)
    points = np.full(
        (*horizontal.shape, len(model.marginals)), 1.0 if on_copula_scale else np.inf
    )
    points[..., column] = horizontal
    points[..., row] = vertical
    evaluate = model.copula_cdf if on_copula_scale else model.cdf
    return np.asarray(evaluate(points))


class MetalogPlotParityScenarioTest(parameterized.TestCase):
    """Scenario 13: code that plots a single metalog plots a joint model."""

    @parameterized.named_parameters(*_METALOG_OPTIONS)
    def test_marginal_gives_a_plotly_figure(self, option):
        """The call under test is the one a single metalog already answers."""
        marginal = _scenario_model(CopulaFamily.EMPIRICAL_BETA).marginals[0]

        figure = _plot_as_a_single_metalog(marginal, option)

        self.assertIs(type(figure), go.Figure)

    @parameterized.named_parameters(*_METALOG_CASES)
    def test_model_gives_a_figure_of_the_marginals_type_and_shows_it_once(
        self, family, option
    ):
        """The same function, unchanged, returns the model's figure after showing it."""
        model = _scenario_model(family)
        from_marginal = _plot_as_a_single_metalog(model.marginals[0], option)

        with mock.patch.object(go.Figure, "show", autospec=True) as show:
            from_model = _plot_as_a_single_metalog(model, option)

        self.assertIs(type(from_model), type(from_marginal))
        show.assert_called_once_with(from_model)

    @parameterized.named_parameters(*_METALOG_CASES)
    def test_metalog_plot_type_gives_the_view_of_the_same_name(self, family, option):
        """``MetalogPlotOptions.CDF`` draws what ``CopulaPlotOptions.CDF`` draws."""
        view = CopulaPlotOptions[option.name]

        figure = _plot_as_a_single_metalog(_scenario_model(family), option)

        expected = _exact_figure(family, CopulaPlotScale.DATA, view)
        np.testing.assert_equal(figure.to_dict(), expected.to_dict())

    @parameterized.named_parameters(*_METALOG_CASES)
    def test_diagonal_panel_is_the_marginals_curve_across_the_window(
        self, family, option
    ):
        """Panel (i, i) is one line: marginal i's quantiles against its function."""
        view = CopulaPlotOptions[option.name]
        model = _scenario_model(family)

        figure = _exact_figure(family, CopulaPlotScale.DATA, view)

        probabilities = np.linspace(*_WINDOW, _PlotCurve.CURVE_POINTS.value)
        diagonal_panels = _diagonal_panels(figure)
        self.assertCountEqual(diagonal_panels, range(len(_IDS)))
        for position, traces in diagonal_panels.items():
            panel = f"diagonal panel {position}"
            marginal = model.marginals[position]
            self.assertLen(traces, 1, panel)
            self.assertIsInstance(traces[0], _POINT_TRACES, panel)
            self.assertEqual(traces[0].mode, "lines", panel)
            np.testing.assert_array_equal(
                traces[0].x, np.asarray(marginal.ppf(probabilities)), err_msg=panel
            )
            np.testing.assert_array_equal(
                traces[0].y,
                _CURVE_HEIGHTS[view](marginal, probabilities),
                err_msg=panel,
            )


class ExactViewsScenarioTest(parameterized.TestCase):
    """Scenario 14: the density, cumulative and survival views, both scales."""

    @parameterized.named_parameters(*_EXACT_CASES)
    def test_pair_panel_is_one_color_mapped_trace_on_the_grid_lines(
        self, family, scale, view
    ):
        """A heat map of 32 by 32 cells, or contours at the 33 by 33 lines."""
        figure = _exact_figure(family, scale, view)

        lines = _grid_lines(_scenario_model(family), scale, _DEFAULT_RESOLUTION)
        cells = _DEFAULT_RESOLUTION if view == _PDF else _DEFAULT_RESOLUTION + 1
        for (row, column), trace in _pair_traces(self, figure, len(_IDS)).items():
            panel = f"panel ({row}, {column})"
            self.assertIs(
                type(trace), go.Heatmap if view == _PDF else go.Contour, panel
            )
            self.assertEqual(_values(trace).shape, (cells, cells), panel)
            for drawn, expected in ((trace.x, lines[column]), (trace.y, lines[row])):
                np.testing.assert_allclose(
                    drawn,
                    expected,
                    rtol=_GRID_LINE_TOLERANCE,
                    atol=_GRID_LINE_TOLERANCE,
                    err_msg=panel,
                )

    @parameterized.named_parameters(*_DENSITY_CASES)
    def test_density_cells_sum_to_the_windows_probability(self, family, scale, view):
        """Cell values times cell areas add up to the pair's share of the window."""
        figure = _exact_figure(family, scale, view)

        expected = _pair_reference(family).cumulative
        for place, trace in _pair_traces(self, figure, len(_IDS)).items():
            np.testing.assert_allclose(
                _cell_probabilities(trace).sum(),
                _window_probability(expected[place]),
                rtol=0.0,
                atol=_WINDOW_ATOL,
                err_msg=f"panel {place}",
            )

    @parameterized.named_parameters(*_DENSITY_CASES)
    def test_density_cells_hold_the_reference_cells_probabilities(
        self, family, scale, view
    ):
        """A cell's value times its area is the reference's rise over the cell."""
        figure = _exact_figure(family, scale, view)

        expected = _pair_reference(family).cumulative
        for place, trace in _pair_traces(self, figure, len(_IDS)).items():
            np.testing.assert_allclose(
                _cell_probabilities(trace),
                np.diff(np.diff(expected[place], axis=0), axis=1),
                rtol=0.0,
                atol=_CELL_ATOL,
                err_msg=f"panel {place}",
            )

    @parameterized.named_parameters(*_DENSITY_CASES)
    def test_density_cells_are_finite_and_not_negative(self, family, scale, view):
        """No density panel holds a negative, infinite or missing value."""
        figure = _exact_figure(family, scale, view)

        for place, trace in _pair_traces(self, figure, len(_IDS)).items():
            density = _values(trace)
            self.assertTrue(np.all(np.isfinite(density)), f"panel {place}")
            self.assertTrue(np.all(density >= 0.0), f"panel {place}")

    @parameterized.named_parameters(*_PROBABILITY_CASES)
    def test_cumulative_and_survival_panels_match_the_reference(
        self, family, scale, view
    ):
        """Beta CDFs row by row, or the double integral of the pair density."""
        figure = _exact_figure(family, scale, view)

        expected = _pair_reference(family)
        self.assertLess(np.nanmax(expected.error), _PAIR_ATOL[family])
        for place, trace in _pair_traces(self, figure, len(_IDS)).items():
            np.testing.assert_allclose(
                _values(trace),
                _reference_values(expected, view)[place],
                rtol=0.0,
                atol=_PAIR_ATOL[family],
                err_msg=f"panel {place}",
            )

    @parameterized.named_parameters(*_STUDENT_T_PROBABILITY_CASES)
    def test_student_t_panels_match_the_closed_form(self, family, scale, view):
        """The fitted degrees of freedom are whole, so the closed form applies."""
        figure = _exact_figure(family, scale, view)

        self.assertTrue(float(_scenario_model(family).df).is_integer())
        expected = _reference_values(_student_t_pair_reference(_closed_form), view)
        for place, trace in _pair_traces(self, figure, len(_IDS)).items():
            np.testing.assert_allclose(
                _values(trace),
                expected[place],
                rtol=0.0,
                atol=_PAIR_ATOL[family],
                err_msg=f"panel {place}",
            )

    @parameterized.named_parameters(*_CUMULATIVE_CASES)
    def test_cumulative_panels_match_the_models_cdf(self, family, scale, view):
        """A pair panel is the joint CDF with the third variable unrestricted."""
        model = _scenario_model(family)

        figure = _exact_figure(family, scale, view)

        for place, trace in _pair_traces(self, figure, len(_IDS)).items():
            np.testing.assert_allclose(
                _values(trace),
                _model_pair_cdf(model, scale, place, trace),
                rtol=0.0,
                atol=_MODEL_CDF_ATOL[family],
                err_msg=f"panel {place}",
            )

    @parameterized.named_parameters(*_PROBABILITY_CASES)
    def test_cumulative_values_rise_and_survival_values_fall_inside_0_to_1(
        self, family, scale, view
    ):
        """Along both axes, up to the family's tolerance between neighbours."""
        figure = _exact_figure(family, scale, view)

        direction = -1.0 if view == _SF else 1.0
        for place, trace in _pair_traces(self, figure, len(_IDS)).items():
            panel = f"panel {place}"
            probabilities = _values(trace)
            self.assertTrue(
                np.all((probabilities >= 0.0) & (probabilities <= 1.0)), panel
            )
            for axis in (0, 1):
                steps = direction * np.diff(probabilities, axis=axis)
                self.assertTrue(np.all(steps >= -_PAIR_ATOL[family]), panel)

    @parameterized.named_parameters(*_OWN_SCALE_CASES)
    def test_nothing_is_drawn_outside_a_variables_support(self, family, scale, view):
        """Nothing below 0 for column 0, nor outside [0, 1] for column 1."""
        figure = _exact_figure(family, scale, view)

        panels = _panels(figure)
        self.assertLen(panels, len(_below_diagonal(len(_IDS))) + len(_IDS))
        for (row, column), traces in panels.items():
            panel = f"panel ({row}, {column})"
            for trace in traces:
                low, high = _SCENARIO_SUPPORTS[column]
                horizontal = np.asarray(trace.x, dtype=np.float64)
                self.assertTrue(
                    np.all((horizontal >= low) & (horizontal <= high)), panel
                )
                if row == column:
                    continue
                low, high = _SCENARIO_SUPPORTS[row]
                vertical = np.asarray(trace.y, dtype=np.float64)
                self.assertTrue(np.all((vertical >= low) & (vertical <= high)), panel)

    @parameterized.named_parameters(*_OWN_SCALE_CASES)
    def test_resolution_64_gives_64_cells_along_each_axis(self, family, scale, view):
        """65 grid lines along each axis, with 64 cells between them."""
        model = _scenario_model(family)

        figure = model.plot(view, scale=scale, resolution=_FINE_RESOLUTION)

        lines = _FINE_RESOLUTION + 1
        cells = _FINE_RESOLUTION if view == _PDF else lines
        for place, trace in _pair_traces(self, figure, len(_IDS)).items():
            panel = f"panel {place}"
            self.assertLen(trace.x, lines, panel)
            self.assertLen(trace.y, lines, panel)
            self.assertEqual(_values(trace).shape, (cells, cells), panel)

    @parameterized.named_parameters(*_OWN_SCALE_CASES)
    def test_resolution_4_fails_and_displays_nothing(self, family, scale, view):
        """Four cells are fewer than a panel may have."""
        model = _scenario_model(family)

        with (
            mock.patch.object(go.Figure, "show", autospec=True) as show,
            self.assertRaises(ValueError) as caught,
        ):
            model.plot(view, scale=scale, resolution=_TOO_COARSE_RESOLUTION)

        self.assertIn("resolution", str(caught.exception))
        show.assert_not_called()


class DependenceViewScenarioTest(parameterized.TestCase):
    """Scenario 15: Kendall's tau for every pair of the 12-variable model."""

    def _matrix(self, figure):
        """Return the one heat map of a dependence figure, and its values.

        Args:
            figure: A dependence figure.

        Returns:
            tuple: The heat map and its (k, k) float64 values.
        """
        self.assertLen(figure.data, 1)
        self.assertIs(type(figure.data[0]), go.Heatmap)
        return figure.data[0], _values(figure.data[0])

    @parameterized.named_parameters(*_FAMILIES)
    def test_figure_is_one_symmetric_matrix_with_a_unit_diagonal(self, family):
        """12 rows and 12 columns, each named by its variable's default label."""
        model = _wide_model(family)
        labels = [_default_label(model, position) for position in range(_WIDE_DIM)]

        figure = model.plot(CopulaPlotOptions.DEPENDENCE)

        heat_map, tau = self._matrix(figure)
        self.assertEqual(tau.shape, (_WIDE_DIM, _WIDE_DIM))
        np.testing.assert_array_equal(tau, tau.T)
        np.testing.assert_array_equal(np.diag(tau), np.ones(_WIDE_DIM))
        np.testing.assert_array_equal(heat_map.x, np.arange(_WIDE_DIM))
        np.testing.assert_array_equal(heat_map.y, np.arange(_WIDE_DIM))
        self.assertSequenceEqual(list(figure.layout.xaxis.ticktext), labels)
        self.assertSequenceEqual(list(figure.layout.yaxis.ticktext), labels)

    def test_student_t_cells_are_the_stored_correlations_kendall_tau(self):
        """Each cell is (2 / pi) arcsin of its pair's correlation."""
        model = _wide_model(_STUDENT_T)

        figure = model.plot(CopulaPlotOptions.DEPENDENCE)

        _, tau = self._matrix(figure)
        expected = 2.0 / np.pi * np.arcsin(np.asarray(model.correlation))
        np.testing.assert_allclose(tau, expected, rtol=0.0, atol=_TAU_ATOL)

    def test_empirical_beta_cells_are_the_datas_tau_b(self):
        """Each cell is ``scipy.stats.kendalltau`` on its two columns of the data."""
        model = _wide_model(CopulaFamily.EMPIRICAL_BETA)

        figure = model.plot(CopulaPlotOptions.DEPENDENCE)

        _, tau = self._matrix(figure)
        data = _wide_data()
        for row, column in _below_diagonal(_WIDE_DIM):
            np.testing.assert_allclose(
                tau[row, column],
                reference.kendall_tau_b(data[:, row], data[:, column]),
                rtol=0.0,
                atol=_TAU_ATOL,
                err_msg=f"columns {row} and {column}",
            )

    @parameterized.named_parameters(*_FAMILIES)
    def test_only_the_empirical_beta_title_names_the_datas_rank_correlation(
        self, family
    ):
        """The Student-t cells are the model's own tau, so its title has no such phrase."""
        model = _wide_model(family)

        figure = model.plot(CopulaPlotOptions.DEPENDENCE)

        self.assertEqual(
            _RANK_CORRELATION_PHRASE in figure.layout.title.text,
            family == CopulaFamily.EMPIRICAL_BETA,
        )

    @parameterized.named_parameters(*_FAMILIES)
    def test_title_names_no_scale_and_both_scales_give_equal_figures(self, family):
        """Kendall's tau is the same on either scale, so the figure is too."""
        model = _wide_model(family)

        figure = model.plot(CopulaPlotOptions.DEPENDENCE)
        on_copula_scale = model.plot(
            CopulaPlotOptions.DEPENDENCE, scale=CopulaPlotScale.COPULA
        )

        for phrase in _SCALE_PHRASES:
            self.assertNotIn(phrase, figure.layout.title.text)
        np.testing.assert_equal(on_copula_scale.to_dict(), figure.to_dict())


# The views of a conditioned scenario of scenario 1's model. The empirical beta
# scenario is scenario 5's mixed condition. The Student-t family takes EQUAL
# conditions only, so its scenario fixes column 0 at 14 and leaves columns 1
# and 2 FREE. Each case is a family and a curve view; its figure is drawn once.
_SCENARIO_VIEW_CASES = tuple(
    (f"{family_name}_{view_name}", family, view)
    for family_name, family in _FAMILIES
    for view_name, view in _EXACT_VIEWS
)
_SCENARIO_PROBABILITY_CASES = tuple(
    case for case in _SCENARIO_VIEW_CASES if case[2] != _PDF
)
_SCENARIO_DENSITY_CASES = tuple(
    case for case in _SCENARIO_VIEW_CASES if case[2] == _PDF
)
_EMPIRICAL_BETA_VIEW_CASES = tuple(
    case for case in _SCENARIO_VIEW_CASES if case[1] == CopulaFamily.EMPIRICAL_BETA
)
# What a scenario has no view of: the copula scale and the dependence view
_SCENARIO_REJECTIONS = (
    ("copula_scale", _CDF, {"scale": CopulaPlotScale.COPULA}),
    ("dependence", CopulaPlotOptions.DEPENDENCE, {}),
)
_SCENARIO_REJECTION_CASES = tuple(
    (f"{family_name}_{name}", family, view, arguments)
    for family_name, family in _FAMILIES
    for name, view, arguments in _SCENARIO_REJECTIONS
)

# The legend names of the marginal's curve and of a single scenario's lines
_MARGINAL_NAME = "marginal"
_LONE_SCENARIO_NAME = "conditional"

# The samples view's title states column 0's value to 6 significant digits with
# trailing zeros dropped, so nothing that continues a number follows the 14.
_FIXED_STATEMENT = re.compile(r"column 0 \(ID 101\) = 14(?![0-9.eE])")

# A batch: column 0 at 12, 14 and 16, the rest of each family's condition as
# above. A batch of 9 is one more than the scenarios a figure shows.
_BATCH_VALUES = (12.0, 14.0, 16.0)
_BATCH_LABELS = ("12 months", "14 months", "16 months")
_TOO_MANY_VALUES = tuple(
    np.linspace(10.0, 18.0, _PlotScenarios.MAX_SCENARIOS.value + 1)
)

# Every variable EQUAL, each at its marginal's 0.75 quantile
_EVERY_VARIABLE_FIXED = ((_EQUAL, _EQUAL_LEVEL, 1.0),) * len(_IDS)

# A conditional density against the NumPy reference, and against the slope of
# scenario.cdf: relative 1e-6. The reference is the mixture of beta densities,
# or the conditional t density, written from its definition. The slope
# combines central differences of 2e-6 and 4e-6 in the marginal's probability
# so that their error in the step squared cancels: a single difference of
# 1e-5 was measured 8e-4 off at the conditional 0.999 quantile, where the
# marginal's tail beyond holds about ten such steps. The combination was
# measured within a relative 1.7e-8 of the reference on every curve point of
# both scenarios, well inside 1e-6; the conditional cdf's rounding over a
# step of 2e-6 is most of it.
_CONDITIONAL_DENSITY_RTOL = 1e-6
_DENSITY_STEP = 2e-6


def _family_condition(model, equal_value):
    """Return the condition of a family's scenario, column 0 at a value.

    Args:
        model: The fitted 3-variable model.
        equal_value: Column 0's value, on its scale.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: For the empirical beta
            family scenario 5's mixed condition; for the Student-t family
            column 0 EQUAL and columns 1 and 2 FREE. Each array has shape (3,).
    """
    if model.family == _STUDENT_T:
        return _equal_condition([equal_value, np.nan, np.nan])
    return _scenario_condition(model, equal_value)


def _batch_condition(model, values):
    """Return one condition per value of column 0, stacked into a batch.

    Args:
        model: The fitted 3-variable model.
        values: Column 0's values, one per scenario.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The (K, 3) modes, lower and
            upper arrays ``condition`` takes.
    """
    conditions = [_family_condition(model, value) for value in values]
    return tuple(np.stack(part) for part in zip(*conditions, strict=True))


@functools.cache
def _plotted_scenario(family):
    """Condition scenario 1's model of one family once, column 0 at 14.

    Args:
        family: The copula family.

    Returns:
        ConditionalMetalogCopula: The family's scenario.
    """
    model = _scenario_model(family)
    return model.condition(*_family_condition(model, _SCENARIO_EQUAL_VALUE))


@functools.cache
def _scenario_figure(family, view):
    """Plot one view of a family's scenario once per case.

    Args:
        family: The copula family.
        view: The plot type.

    Returns:
        go.Figure: The figure the scenario's ``plot`` returned.
    """
    return _plotted_scenario(family).plot(view)


@functools.cache
def _scenario_batch(family):
    """Condition scenario 1's model of one family on column 0 at 12, 14 and 16.

    Args:
        family: The copula family.

    Returns:
        ConditionalMetalogCopula: The batch of 3 scenarios.
    """
    model = _scenario_model(family)
    return model.condition(*_batch_condition(model, _BATCH_VALUES))


@functools.cache
def _batch_figure(family, view):
    """Plot one view of a family's batch once, named by ``scenario_labels``.

    Args:
        family: The copula family.
        view: The density, cumulative or survival plot type.

    Returns:
        go.Figure: The figure the batch's ``plot`` returned.
    """
    return _scenario_batch(family).plot(view, scenario_labels=list(_BATCH_LABELS))


def _curve_panels(test_case, figure, size):
    """Return the traces of each panel of a curve view, in variable order.

    Panels fill rows from the top, each row from the left, so the panels
    sorted by (row, column) belong to the plotted variables in order.

    Args:
        test_case: The running test case.
        figure: A scenario's density, cumulative or survival figure.
        size: The number of plotted variables.

    Returns:
        list: The traces of each panel.
    """
    panels = _panels(figure)
    test_case.assertLen(panels, size)
    return [panels[place] for place in sorted(panels)]


def _is_mark(trace):
    """Return whether a line trace is a mark: a vertical line at one value.

    Args:
        trace: A line trace of a curve panel.

    Returns:
        bool: True when every x of the trace is the same value.
    """
    return np.unique(np.asarray(trace.x, dtype=np.float64)).size == 1


def _named_lines(panel, name):
    """Return a panel's curves and marks of one legend name, in drawing order.

    Args:
        panel: The traces of one panel.
        name: The legend name.

    Returns:
        tuple[list, list]: The curves and the marks.
    """
    named = [trace for trace in panel if trace.name == name]
    return (
        [trace for trace in named if not _is_mark(trace)],
        [trace for trace in named if _is_mark(trace)],
    )


def _stored_marks(scenario, column):
    """Return where a scenario's marks belong in a variable's panel.

    Args:
        scenario: One scenario.
        column: The variable's column position.

    Returns:
        list[float]: The stored value of an EQUAL variable, each finite stored
            end of an INTERVAL one, and nothing for a FREE one.
    """
    mode = int(np.asarray(scenario.modes)[column])
    ends = (
        float(np.asarray(scenario.lower)[column]),
        float(np.asarray(scenario.upper)[column]),
    )
    if mode == _EQUAL:
        return [ends[0]]
    if mode == _INTERVAL:
        return [end for end in ends if np.isfinite(end)]
    return []


def _assert_scenario_lines(test_case, panel, scenario, column, name):
    """Assert a panel draws a scenario's curve and marks as its modes say.

    Args:
        test_case: The running test case.
        panel: The traces of the variable's panel.
        scenario: One scenario.
        column: The variable's column position.
        name: The scenario's legend name.
    """
    curves, marks = _named_lines(panel, name)
    equal = int(np.asarray(scenario.modes)[column]) == _EQUAL
    message = f"column {column}, {name}"
    test_case.assertLen(curves, 0 if equal else 1, message)
    test_case.assertEqual(
        sorted(float(mark.x[0]) for mark in marks),
        sorted(_stored_marks(scenario, column)),
        message,
    )


def _varying_columns(scenario):
    """Return the column positions a scenario doesn't fix.

    Args:
        scenario: One scenario.

    Returns:
        list[int]: Every column whose mode isn't EQUAL, in order.
    """
    return [
        column
        for column, mode in enumerate(np.asarray(scenario.modes))
        if mode != _EQUAL
    ]


def _conditional_curve(test_case, figure, scenario, column):
    """Return the one conditional curve of a single scenario's variable.

    Args:
        test_case: The running test case.
        figure: The scenario's density, cumulative or survival figure.
        scenario: The scenario.
        column: A column it doesn't fix.

    Returns:
        The curve's trace.
    """
    panel = _curve_panels(test_case, figure, len(_IDS))[column]
    curves, _ = _named_lines(panel, _LONE_SCENARIO_NAME)
    test_case.assertLen(curves, 1, f"column {column}")
    return curves[0]


def _conditional_cdf(scenario, column, values):
    """Evaluate a scenario's conditional CDF of one variable.

    Args:
        scenario: One scenario.
        column: The variable's column position.
        values: The (m,) values of that variable.

    Returns:
        np.ndarray: The (m,) conditional CDFs. The other columns of the
            points ``cdf`` takes hold each variable's conditional median.
    """
    median = np.asarray(scenario.ppf(np.full(len(_IDS), 0.5)))
    points = np.tile(median, (len(values), 1))
    points[:, column] = values
    return np.asarray(scenario.cdf(points))[:, column]


def _empirical_beta_reference(scenario, t):
    """Evaluate the empirical beta reference at a scenario's stored fields.

    Args:
        scenario: An empirical beta scenario.
        t: The (m, d) copula-scale logits.

    Returns:
        np.ndarray: The (m, d) densities with respect to u.
    """
    parent = scenario.parent
    return reference.empirical_beta_conditional_marginal_pdf(
        np.asarray(parent.ranks)[: int(parent.num_rows)],
        np.asarray(scenario.modes),
        np.asarray(scenario.lower_logit),
        np.asarray(scenario.upper_logit),
        t,
    )


def _student_t_reference(scenario, t):
    """Evaluate the conditional t reference at a scenario's stored fields.

    Args:
        scenario: A Student-t scenario of EQUAL and FREE variables.
        t: The (m, d) copula-scale logits.

    Returns:
        np.ndarray: The (m, d) densities with respect to u.
    """
    parent = scenario.parent
    modes = np.asarray(scenario.modes)
    value_logit = np.array(
        [
            special.logit(float(marginal.cdf(jnp.asarray(value))))
            if mode == _EQUAL
            else 0.0
            for marginal, value, mode in zip(
                parent.marginals, np.asarray(scenario.lower), modes, strict=True
            )
        ]
    )
    return reference.student_t_conditional_marginal_pdf(
        np.asarray(parent.correlation), float(parent.df), modes, value_logit, t
    )


_COPULA_SCALE_REFERENCE = {
    CopulaFamily.EMPIRICAL_BETA: _empirical_beta_reference,
    _STUDENT_T: _student_t_reference,
}


def _reference_density(scenario, column, values):
    """Return a variable's conditional density on its own scale, from the reference.

    The density on the variable's scale is the copula-scale density at the
    marginal's CDF of the value times the marginal's density there.

    Args:
        scenario: One scenario.
        column: A column it doesn't fix.
        values: The (m,) values of that variable.

    Returns:
        np.ndarray: The (m,) densities.
    """
    parent = scenario.parent
    marginal = parent.marginals[column]
    levels = np.asarray(marginal.cdf(jnp.asarray(values)))
    t = np.zeros((len(values), len(parent.marginals)))
    t[:, column] = special.logit(levels)
    copula_density = _COPULA_SCALE_REFERENCE[parent.family](scenario, t)[:, column]
    return copula_density * np.asarray(marginal.pdf(jnp.asarray(levels)))


def _cdf_slope(scenario, column, values):
    """Return the slope of a scenario's conditional CDF by central differences.

    Two central differences, of steps h and 2h, are combined as
    (4 D(h) - D(2h)) / 3, which cancels their error in h squared. h is
    _DENSITY_STEP in the marginal's probability, divided by the marginal's
    density at each value.

    Args:
        scenario: One scenario.
        column: A column it doesn't fix.
        values: The (m,) values of that variable.

    Returns:
        np.ndarray: The (m,) slopes: the density on the variable's scale.
    """
    marginal = scenario.parent.marginals[column]
    marginal_density = np.asarray(marginal.pdf(marginal.cdf(jnp.asarray(values))))
    step = _DENSITY_STEP / marginal_density
    short, long = (
        reference.central_difference(
            lambda points: _conditional_cdf(scenario, column, points),
            values,
            multiple * step,
        )
        for multiple in (1.0, 2.0)
    )
    return (4.0 * short - long) / 3.0


def _assert_fails_displaying_nothing(test_case, plot_call):
    """Assert a plot call fails with a ValueError and displays nothing.

    Args:
        test_case: The running test case.
        plot_call: A function of no arguments that calls ``plot``.

    Returns:
        str: The error's message.
    """
    with (
        mock.patch.object(go.Figure, "show", autospec=True) as show,
        test_case.assertRaises(ValueError) as caught,
    ):
        plot_call()
    test_case.assertNotIsInstance(caught.exception, NotImplementedError)
    show.assert_not_called()
    return str(caught.exception)


class ScenarioPlotParityScenarioTest(parameterized.TestCase):
    """Scenario 13 on a scenario: the single metalog's call plots it too."""

    @parameterized.named_parameters(*_METALOG_CASES)
    def test_scenario_gives_a_figure_of_the_marginals_type_and_shows_it_once(
        self, family, option
    ):
        """The same function, unchanged, returns the scenario's figure after showing it."""
        scenario = _plotted_scenario(family)
        from_marginal = _plot_as_a_single_metalog(scenario.parent.marginals[0], option)

        with mock.patch.object(go.Figure, "show", autospec=True) as show:
            from_scenario = _plot_as_a_single_metalog(scenario, option)

        self.assertIs(type(from_scenario), type(from_marginal))
        show.assert_called_once_with(from_scenario)

    @parameterized.named_parameters(*_METALOG_CASES)
    def test_metalog_plot_type_gives_the_scenarios_view_of_the_same_name(
        self, family, option
    ):
        """``MetalogPlotOptions.CDF`` draws what ``CopulaPlotOptions.CDF`` draws."""
        view = CopulaPlotOptions[option.name]

        figure = _plot_as_a_single_metalog(_plotted_scenario(family), option)

        expected = _scenario_figure(family, view)
        np.testing.assert_equal(figure.to_dict(), expected.to_dict())


class ScenarioCurveViewsScenarioTest(parameterized.TestCase):
    """Scenarios 16 and 18: a scenario's density, cumulative and survival views."""

    @parameterized.named_parameters(*_SCENARIO_VIEW_CASES)
    def test_each_variables_panel_holds_its_marginals_curve(self, family, view):
        """Panel i is labelled for variable i and draws marginal i's curve once."""
        model = _scenario_model(family)

        figure = _scenario_figure(family, view)

        probabilities = np.linspace(*_WINDOW, _PlotCurve.CURVE_POINTS.value)
        panels = _curve_panels(self, figure, len(_IDS))
        for column, panel in enumerate(panels):
            message = f"column {column}"
            marginal = model.marginals[column]
            curves, marks = _named_lines(panel, _MARGINAL_NAME)
            self.assertLen(curves, 1, message)
            self.assertEmpty(marks, message)
            self.assertEqual(curves[0].mode, "lines", message)
            np.testing.assert_array_equal(
                curves[0].x, np.asarray(marginal.ppf(probabilities)), err_msg=message
            )
            np.testing.assert_array_equal(
                curves[0].y,
                _CURVE_HEIGHTS[view](marginal, probabilities),
                err_msg=message,
            )
            horizontal = _layout_axis(figure, curves[0], "x")
            self.assertEqual(
                horizontal.title.text, _default_label(model, column), message
            )

    @parameterized.named_parameters(*_SCENARIO_VIEW_CASES)
    def test_each_panel_draws_the_conditions_curve_and_marks(self, family, view):
        """EQUAL: a mark at the value; INTERVAL: a curve and its finite ends; FREE: a curve."""
        scenario = _plotted_scenario(family)

        figure = _scenario_figure(family, view)

        panels = _curve_panels(self, figure, len(_IDS))
        for column, panel in enumerate(panels):
            _assert_scenario_lines(self, panel, scenario, column, _LONE_SCENARIO_NAME)
            self.assertEqual(
                {trace.name for trace in panel},
                {_MARGINAL_NAME, _LONE_SCENARIO_NAME},
                f"column {column}",
            )

    @parameterized.named_parameters(*_SCENARIO_VIEW_CASES)
    def test_marks_span_the_marginals_curve(self, family, view):
        """Each mark is a vertical line at least as tall as the marginal's curve."""
        figure = _scenario_figure(family, view)

        panels = _curve_panels(self, figure, len(_IDS))
        for column, panel in enumerate(panels):
            (marginal,), _ = _named_lines(panel, _MARGINAL_NAME)
            _, marks = _named_lines(panel, _LONE_SCENARIO_NAME)
            for mark in marks:
                heights = np.asarray(mark.y, dtype=np.float64)
                message = f"column {column}, mark at {mark.x[0]}"
                self.assertLessEqual(heights.min(), np.min(marginal.y), message)
                self.assertGreaterEqual(heights.max(), np.max(marginal.y), message)

    @parameterized.named_parameters(*_EMPIRICAL_BETA_VIEW_CASES)
    def test_interval_variables_curve_lies_inside_its_interval(self, family, view):
        """Column 1's conditional curve lies above its 0.9 quantile."""
        scenario = _plotted_scenario(family)

        figure = _scenario_figure(family, view)

        curve = _conditional_curve(self, figure, scenario, 1)
        values = np.asarray(curve.x, dtype=np.float64)
        self.assertTrue(np.all(values > np.asarray(scenario.lower)[1]))
        self.assertTrue(np.all(values <= np.asarray(scenario.upper)[1]))

    @parameterized.named_parameters(*_SCENARIO_VIEW_CASES)
    def test_legend_tells_the_curves_apart_by_name_and_dash(self, family, view):
        """One legend entry each for the marginal and the scenario, dashed differently."""
        scenario = _plotted_scenario(family)

        figure = _scenario_figure(family, view)

        self.assertEqual(
            [trace.name for trace in figure.data if trace.showlegend is not False],
            [_MARGINAL_NAME, _LONE_SCENARIO_NAME],
        )
        panel = _curve_panels(self, figure, len(_IDS))[_FREE_COLUMN]
        (marginal,), _ = _named_lines(panel, _MARGINAL_NAME)
        curve = _conditional_curve(self, figure, scenario, _FREE_COLUMN)
        self.assertNotEqual(curve.line.dash, marginal.line.dash)

    @parameterized.named_parameters(*_SCENARIO_VIEW_CASES)
    def test_curve_runs_along_the_scenarios_quantiles_across_the_window(
        self, family, view
    ):
        """A conditional curve's values are ``scenario.ppf`` of the window's probabilities."""
        scenario = _plotted_scenario(family)
        probabilities = np.linspace(*_WINDOW, _PlotCurve.CURVE_POINTS.value)

        figure = _scenario_figure(family, view)

        quantiles = np.asarray(
            scenario.ppf(np.tile(probabilities[:, None], (1, len(_IDS))))
        )
        for column in _varying_columns(scenario):
            curve = _conditional_curve(self, figure, scenario, column)
            _assert_quantiles_match(
                np.asarray(curve.x, dtype=np.float64)[:, None],
                quantiles[:, [column]],
                f"column {column}",
            )

    @parameterized.named_parameters(*_SCENARIO_PROBABILITY_CASES)
    def test_scenarios_cdf_at_the_plotted_values_is_the_plotted_probability(
        self, family, view
    ):
        """``scenario.cdf`` (or one minus it) at a curve's values is its height, within 1e-10."""
        scenario = _plotted_scenario(family)

        figure = _scenario_figure(family, view)

        for column in _varying_columns(scenario):
            curve = _conditional_curve(self, figure, scenario, column)
            cumulative = _conditional_cdf(
                scenario, column, np.asarray(curve.x, dtype=np.float64)
            )
            expected = 1.0 - cumulative if view == _SF else cumulative
            np.testing.assert_allclose(
                np.asarray(curve.y, dtype=np.float64),
                expected,
                rtol=0.0,
                atol=_CONDITIONAL_CDF_ATOL,
                err_msg=f"column {column}",
            )

    @parameterized.named_parameters(*_SCENARIO_DENSITY_CASES)
    def test_density_matches_the_reference(self, family, view):
        """Each plotted conditional density is the reference's, within a relative 1e-6."""
        scenario = _plotted_scenario(family)

        figure = _scenario_figure(family, view)

        for column in _varying_columns(scenario):
            curve = _conditional_curve(self, figure, scenario, column)
            values = np.asarray(curve.x, dtype=np.float64)
            np.testing.assert_allclose(
                np.asarray(curve.y, dtype=np.float64),
                _reference_density(scenario, column, values),
                rtol=_CONDITIONAL_DENSITY_RTOL,
                atol=0.0,
                err_msg=f"column {column}",
            )

    @parameterized.named_parameters(*_SCENARIO_DENSITY_CASES)
    def test_density_matches_the_slope_of_the_scenarios_cdf(self, family, view):
        """Each plotted density is a central difference of ``scenario.cdf``, within 1e-6."""
        scenario = _plotted_scenario(family)

        figure = _scenario_figure(family, view)

        for column in _varying_columns(scenario):
            curve = _conditional_curve(self, figure, scenario, column)
            values = np.asarray(curve.x, dtype=np.float64)
            np.testing.assert_allclose(
                np.asarray(curve.y, dtype=np.float64),
                _cdf_slope(scenario, column, values),
                rtol=_CONDITIONAL_DENSITY_RTOL,
                atol=0.0,
                err_msg=f"column {column}",
            )


class ScenarioSamplesViewScenarioTest(parameterized.TestCase):
    """Scenarios 16 and 18: a scenario's samples, and the views it has none of."""

    @parameterized.named_parameters(*_FAMILIES)
    def test_points_are_the_scenarios_samples_of_the_columns_not_fixed(self, family):
        """Columns 1 and 2 are plotted, ``scenario.rvs`` with the default settings."""
        scenario = _plotted_scenario(family)

        figure = _scenario_figure(family, _SAMPLES)

        samples = np.asarray(scenario.rvs(_default_plot_settings()))
        _assert_points_are(self, figure, samples[:, _varying_columns(scenario)])

    @parameterized.named_parameters(*_FAMILIES)
    def test_title_states_the_fixed_variable_and_its_value(self, family):
        """The title says ``column 0 (ID 101) = 14``."""
        figure = _scenario_figure(family, _SAMPLES)

        self.assertRegex(figure.layout.title.text, _FIXED_STATEMENT)

    @parameterized.named_parameters(*_FAMILIES)
    def test_each_diagonal_curve_is_the_conditional_density(self, family):
        """A diagonal panel's curve matches the reference within a relative 1e-6."""
        scenario = _plotted_scenario(family)
        columns = _varying_columns(scenario)

        figure = _scenario_figure(family, _SAMPLES)

        diagonal_panels = _diagonal_panels(figure)
        self.assertCountEqual(diagonal_panels, range(len(columns)))
        for position, traces in diagonal_panels.items():
            message = f"diagonal panel {position}"
            curves = [trace for trace in traces if isinstance(trace, _POINT_TRACES)]
            self.assertLen(curves, 1, message)
            values = np.asarray(curves[0].x, dtype=np.float64)
            np.testing.assert_allclose(
                np.asarray(curves[0].y, dtype=np.float64),
                _reference_density(scenario, columns[position], values),
                rtol=_CONDITIONAL_DENSITY_RTOL,
                atol=0.0,
                err_msg=message,
            )

    @parameterized.named_parameters(*_SCENARIO_REJECTION_CASES)
    def test_view_the_scenario_has_none_of_fails_and_displays_nothing(
        self, family, view, arguments
    ):
        """The copula scale and the dependence view raise a ValueError."""
        scenario = _plotted_scenario(family)

        _assert_fails_displaying_nothing(self, lambda: scenario.plot(view, **arguments))


class ScenarioBatchScenarioTest(parameterized.TestCase):
    """Scenarios 17 and 18: three scenarios of one model in one figure."""

    @parameterized.named_parameters(*_FAMILIES)
    def test_each_panel_has_one_marginal_curve_and_each_scenarios_lines(self, family):
        """One marginal curve, then each scenario's curve or marks, by its label."""
        batch = _scenario_batch(family)

        figure = _batch_figure(family, _CDF)

        self.assertEqual(
            [trace.name for trace in figure.data if trace.showlegend is not False],
            [_MARGINAL_NAME, *_BATCH_LABELS],
        )
        panels = _curve_panels(self, figure, len(_IDS))
        for column, panel in enumerate(panels):
            curves, marks = _named_lines(panel, _MARGINAL_NAME)
            self.assertLen(curves, 1, f"column {column}")
            self.assertEmpty(marks, f"column {column}")
            self.assertEqual(
                {trace.name for trace in panel},
                {_MARGINAL_NAME, *_BATCH_LABELS},
                f"column {column}",
            )
            for position, label in enumerate(_BATCH_LABELS):
                _assert_scenario_lines(
                    self, panel, _member(batch, position), column, label
                )

    @parameterized.named_parameters(*_FAMILIES)
    def test_scenarios_are_named_by_position_from_0_by_default(self, family):
        """Without ``scenario_labels`` the legend says scenario 0, 1 and 2."""
        figure = _scenario_batch(family).plot(_CDF)

        self.assertEqual(
            [trace.name for trace in figure.data if trace.showlegend is not False],
            [_MARGINAL_NAME, *(f"scenario {s}" for s in range(len(_BATCH_VALUES)))],
        )

    @parameterized.named_parameters(*_SCENARIO_VIEW_CASES)
    def test_each_scenarios_lines_are_those_it_draws_alone(self, family, view):
        """Scenario s's curves and marks are, bit for bit, its own figure's."""
        batch = _scenario_batch(family)

        figure = _batch_figure(family, view)

        panels = _curve_panels(self, figure, len(_IDS))
        for position, label in enumerate(_BATCH_LABELS):
            alone = _curve_panels(self, _member(batch, position).plot(view), len(_IDS))
            for column, panel in enumerate(panels):
                expected = [
                    trace for trace in alone[column] if trace.name != _MARGINAL_NAME
                ]
                actual = [trace for trace in panel if trace.name == label]
                message = f"{label}, column {column}"
                self.assertLen(actual, len(expected), message)
                for drawn, own in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(drawn.x, own.x, err_msg=message)
                    np.testing.assert_array_equal(drawn.y, own.y, err_msg=message)

    @parameterized.named_parameters(*_FAMILIES)
    def test_samples_of_a_batch_fail_saying_to_plot_one_scenario(self, family):
        """The samples view takes one scenario of the batch."""
        batch = _scenario_batch(family)

        message = _assert_fails_displaying_nothing(self, lambda: batch.plot(_SAMPLES))

        self.assertIn("plot the samples of one scenario of the batch", message)

    @parameterized.named_parameters(*_FAMILIES)
    def test_batch_of_9_fails_naming_the_limit_of_8(self, family):
        """A figure shows at most 8 scenarios."""
        model = _scenario_model(family)
        batch = model.condition(*_batch_condition(model, _TOO_MANY_VALUES))

        message = _assert_fails_displaying_nothing(self, lambda: batch.plot(_CDF))

        self.assertIn(f"from 1 to {_PlotScenarios.MAX_SCENARIOS.value}", message)
        self.assertIn(f"got a batch of {len(_TOO_MANY_VALUES)}", message)


class EveryVariableFixedScenarioTest(parameterized.TestCase):
    """A scenario in which every variable is EQUAL: marginals and marks only."""

    @parameterized.named_parameters(*_SCENARIO_VIEW_CASES)
    def test_each_panel_shows_the_marginal_and_a_mark_at_the_value(self, family, view):
        """No conditional curve anywhere; one mark per panel at the stored value."""
        model = _scenario_model(family)
        scenario = model.condition(*_level_condition(model, _EVERY_VARIABLE_FIXED))

        figure = scenario.plot(view)

        panels = _curve_panels(self, figure, len(_IDS))
        for column, panel in enumerate(panels):
            curves, marks = _named_lines(panel, _MARGINAL_NAME)
            self.assertLen(curves, 1, f"column {column}")
            self.assertEmpty(marks, f"column {column}")
            _assert_scenario_lines(self, panel, scenario, column, _LONE_SCENARIO_NAME)

    @parameterized.named_parameters(*_FAMILIES)
    def test_samples_fail_saying_every_variable_is_fixed(self, family):
        """Nothing in the scenario varies, so it has no samples to draw."""
        model = _scenario_model(family)
        scenario = model.condition(*_level_condition(model, _EVERY_VARIABLE_FIXED))

        message = _assert_fails_displaying_nothing(
            self, lambda: scenario.plot(_SAMPLES)
        )

        self.assertIn("every variable in variables is fixed", message)


# The model check: scenario 1's model with the 5,000 rows it was fitted to.
# Each case is a family and a scale; its figure is drawn once.
_OVERLAY_CASES = tuple(
    (f"{family_name}_{scale_name}", family, scale)
    for family_name, family in _FAMILIES
    for scale_name, scale, _ in _PLOT_SCALES
)
_ONE_ROW = 1

# The data series against the data: on the variables' own scales the data as
# given, bit for bit. On the copula scale each value is its average rank, a
# whole or half number, divided by n + 1; both are exact in float64, so only
# the division rounds, and 1e-15 allows a few units in the last place of a
# number in [0, 1] (one is 1.1e-16 at 1) for a library that divides another way.
_DATA_SERIES_ATOL = {CopulaPlotScale.DATA: 0.0, CopulaPlotScale.COPULA: 1e-15}

# The calls every plot rejects, with the name of the problem the error states.
# A bare integer isn't a plot type even when it equals a member's value
# (2 is CDF's), and 7 is no member's.
_EXPLICIT_RESOLUTION = 32
_MODEL_REJECTIONS = (
    ("string", "pdf", {}, "plot_option"),
    ("not_a_members_value", 7, {}, "plot_option"),
    ("bare_integer_of_a_member", 2, {}, "plot_option"),
    (
        "samples_with_a_resolution",
        _SAMPLES,
        {"resolution": _EXPLICIT_RESOLUTION},
        "resolution",
    ),
    (
        "density_with_sampling_settings",
        CopulaPlotOptions.PDF,
        {"rv_params": _default_plot_settings()},
        "rv_params",
    ),
    (
        "dependence_of_one_variable",
        CopulaPlotOptions.DEPENDENCE,
        {"variables": [0]},
        "variables",
    ),
)
_MODEL_REJECTION_CASES = tuple(
    (f"{family_name}_{name}", family, plot_option, arguments, problem)
    for family_name, family in _FAMILIES
    for name, plot_option, arguments, problem in _MODEL_REJECTIONS
)
_SCENARIO_ARGUMENT_REJECTIONS = (
    ("resolution", {"resolution": _EXPLICIT_RESOLUTION}, "resolution"),
    ("scenario_labels", {"scenario_labels": ["a"]}, "scenario_labels"),
)
_SCENARIO_ARGUMENT_REJECTION_CASES = tuple(
    (f"{family_name}_{name}", family, arguments, problem)
    for family_name, family in _FAMILIES
    for name, arguments, problem in _SCENARIO_ARGUMENT_REJECTIONS
)
_NUM_BATCHED_FITS = 4


def _with_a_nan(data):
    """Return a copy of the data with one value replaced by NaN.

    Args:
        data: The (n, 3) data, left unchanged.

    Returns:
        np.ndarray: The copy, NaN in its last column at row 17.
    """
    copy = np.array(data, dtype=np.float64)
    copy[_NAN_ROW, -1] = np.nan
    return copy


def _two_columns(data):
    """Return the data's first two columns, one fewer than the model has.

    Args:
        data: The (n, 3) data.

    Returns:
        np.ndarray: The (n, 2) data.
    """
    return data[:, :2]


def _no_rows(data):
    """Return the data with every row left out.

    Args:
        data: The (n, 3) data.

    Returns:
        np.ndarray: The (0, 3) data.
    """
    return data[:0]


_BAD_DATA_CASES = tuple(
    (f"{family_name}_{name}", family, spoil)
    for family_name, family in _FAMILIES
    for name, spoil in (
        ("two_columns", _two_columns),
        ("a_nan", _with_a_nan),
        ("no_rows", _no_rows),
    )
)


@functools.cache
def _overlay_figure(family, scale, num_rows=_NUM_ROWS):
    """Plot scenario 1's model with its data, once per case.

    Args:
        family: The copula family.
        scale: The scale the figure is drawn on.
        num_rows: How many of the data's rows, from the first, to pass.

    Returns:
        go.Figure: The figure ``plot`` returned.
    """
    data = _scenario_data()[:num_rows]
    return _scenario_model(family).plot(_SAMPLES, scale=scale, data=data)


def _expected_data_series(data, scale):
    """Return what the data series of a figure holds, column for column.

    Args:
        data: The (n, 3) data passed to ``plot``.
        scale: The scale the figure is drawn on.

    Returns:
        np.ndarray: The data as given on the variables' own scales; on the
            copula scale each value's average rank in its column over n + 1.
    """
    if scale == CopulaPlotScale.COPULA:
        return stats.rankdata(data, axis=0, method="average") / (len(data) + 1)
    return np.asarray(data, dtype=np.float64)


def _overlay_series(test_case, figure):
    """Return the two series of points of each pair panel of a figure with data.

    Args:
        test_case: The running test case.
        figure: A samples figure of the 3-variable model, drawn with data.

    Returns:
        dict: The samples' trace and then the data's trace of each pair panel,
            by (row, column).
    """
    pair_panels = _pair_panels(figure)
    test_case.assertCountEqual(pair_panels, _below_diagonal(len(_IDS)))
    series = {}
    for place, traces in pair_panels.items():
        points = [trace for trace in traces if isinstance(trace, _POINT_TRACES)]
        test_case.assertLen(points, 2, f"panel {place}")
        series[place] = points
    return series


def _assert_data_series_is(test_case, figure, data, scale):
    """Assert each pair panel's data series is the data, or its ranks.

    Args:
        test_case: The running test case.
        figure: A samples figure of the 3-variable model, drawn with data.
        data: The (n, 3) data passed to ``plot``.
        scale: The scale the figure is drawn on.
    """
    expected = _expected_data_series(data, scale)
    for (row, column), (_, drawn) in _overlay_series(test_case, figure).items():
        panel = f"panel ({row}, {column})"
        for plotted, position in ((drawn.x, column), (drawn.y, row)):
            np.testing.assert_allclose(
                np.asarray(plotted, dtype=np.float64),
                expected[:, position],
                rtol=0.0,
                atol=_DATA_SERIES_ATOL[scale],
                err_msg=panel,
            )


def _figure_numbers(node):
    """Yield every number a figure's parsed JSON holds, at any depth.

    Plotly writes a NumPy array as a typed array, ``{"dtype": "f8", "bdata":
    <base64 bytes>}``, so each such array is decoded and its every element
    yielded as well as the plain numbers.

    Args:
        node: A value ``json.loads(figure.to_json())`` returned.

    Yields:
        float: Each number, as a float.
    """
    if isinstance(node, dict) and "bdata" in node:
        values = np.frombuffer(base64.b64decode(node["bdata"]), dtype=node["dtype"])
        yield from values.astype(np.float64).tolist()
    elif isinstance(node, dict):
        for value in node.values():
            yield from _figure_numbers(value)
    elif isinstance(node, list):
        for value in node:
            yield from _figure_numbers(value)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield float(node)


def _numbers_in(figure):
    """Return the set of numbers in a figure's JSON.

    Args:
        figure: The figure.

    Returns:
        set[float]: Every number ``figure.to_json()`` holds.
    """
    return set(_figure_numbers(json.loads(figure.to_json())))


@functools.cache
def _batched_plot_model(family):
    """Fit the first 4 of scenario 8's datasets in one call, once per family.

    Args:
        family: The copula family.

    Returns:
        MetalogCopula: The batched model of 4 fits of 1,000 rows and 3 columns.
    """
    return _fit_scenario_entries(_batch_data()[:_NUM_BATCHED_FITS], family)


def _without_coefficients(model):
    """Return the model with its first marginal's coefficients taken away.

    Args:
        model: The fitted 3-variable model.

    Returns:
        MetalogCopula: The same model whose first marginal has no coefficients,
            so it isn't fitted.
    """
    unfitted = model.marginals[0].replace(a=jnp.zeros((0,)))
    return model.replace(marginals=(unfitted, *model.marginals[1:]))


class ModelCheckScenarioTest(parameterized.TestCase):
    """Scenario 19: the samples of scenario 1's model with the data it was fitted to."""

    @parameterized.named_parameters(*_OVERLAY_CASES)
    def test_every_pair_panel_draws_the_samples_then_the_data(self, family, scale):
        """The first series is the model's samples, the second the data or its ranks."""
        figure = _overlay_figure(family, scale)

        samples = _sampled(_scenario_model(family), scale, _DEFAULT_SETTINGS)
        for (row, column), (drawn, _) in _overlay_series(self, figure).items():
            panel = f"panel ({row}, {column})"
            np.testing.assert_array_equal(drawn.x, samples[:, column], err_msg=panel)
            np.testing.assert_array_equal(drawn.y, samples[:, row], err_msg=panel)
        _assert_data_series_is(self, figure, _scenario_data(), scale)

    @parameterized.named_parameters(*_OVERLAY_CASES)
    def test_legend_names_each_series_once_and_their_markers_differ(
        self, family, scale
    ):
        """The samples and the data have one legend entry each and their own symbols."""
        figure = _overlay_figure(family, scale)

        legend = [trace.name for trace in figure.data if trace.showlegend is not False]
        series = _overlay_series(self, figure)
        names = {(samples.name, data.name) for samples, data in series.values()}
        self.assertLen(names, 1)
        ((samples_name, data_name),) = names
        self.assertTrue(samples_name)
        self.assertTrue(data_name)
        self.assertNotEqual(samples_name, data_name)
        self.assertEqual(legend.count(samples_name), 1)
        self.assertEqual(legend.count(data_name), 1)
        for place, (samples, data) in series.items():
            self.assertNotEqual(
                samples.marker.symbol, data.marker.symbol, f"panel {place}"
            )

    @parameterized.named_parameters(*_OVERLAY_CASES)
    def test_one_row_is_drawn_at_one_half_on_the_copula_scale(self, family, scale):
        """A single row is drawn as given, or as rank 1 over 2."""
        figure = _overlay_figure(family, scale, _ONE_ROW)

        data = _scenario_data()[:_ONE_ROW]
        _assert_data_series_is(self, figure, data, scale)
        if scale == CopulaPlotScale.COPULA:
            for place, (_, drawn) in _overlay_series(self, figure).items():
                np.testing.assert_array_equal(drawn.x, [0.5], err_msg=f"{place}")
                np.testing.assert_array_equal(drawn.y, [0.5], err_msg=f"{place}")

    @parameterized.named_parameters(*_BAD_DATA_CASES)
    def test_data_not_finite_or_not_n_by_3_fails_and_displays_nothing(
        self, family, spoil
    ):
        """2 columns, a NaN or no rows: a ValueError that names the data."""
        model = _scenario_model(family)
        data = spoil(_scenario_data())

        message = _assert_fails_displaying_nothing(
            self, lambda: model.plot(_SAMPLES, data=data)
        )

        self.assertIn("data", message)

    @parameterized.named_parameters(*_FAMILIES)
    def test_only_a_figure_drawn_with_the_data_holds_its_values(self, family):
        """No number of a figure drawn without the data is a data value."""
        data_values = set(_scenario_data().ravel().tolist())

        without_data = _scenario_model(family).plot(_SAMPLES)

        self.assertEmpty(data_values.intersection(_numbers_in(without_data)))
        with_data = _overlay_figure(family, CopulaPlotScale.DATA)
        self.assertEmpty(data_values.difference(_numbers_in(with_data)))


class RejectionsScenarioTest(parameterized.TestCase):
    """Scenario 20: calls every plot rejects before drawing anything."""

    @parameterized.named_parameters(*_MODEL_REJECTION_CASES)
    def test_model_call_fails_naming_the_problem(
        self, family, plot_option, arguments, problem
    ):
        """A ValueError that names the argument at fault, and nothing displayed."""
        model = _scenario_model(family)

        message = _assert_fails_displaying_nothing(
            self, lambda: model.plot(plot_option, **arguments)
        )

        self.assertIn(problem, message)

    @parameterized.named_parameters(*_SCENARIO_ARGUMENT_REJECTION_CASES)
    def test_single_scenario_call_fails_naming_the_argument(
        self, family, arguments, problem
    ):
        """A scenario takes no resolution, and one scenario takes no labels."""
        scenario = _plotted_scenario(family)

        message = _assert_fails_displaying_nothing(
            self, lambda: scenario.plot(_CDF, **arguments)
        )

        self.assertIn(problem, message)

    @parameterized.named_parameters(*_FAMILIES)
    def test_batched_model_fails_saying_to_plot_one_model(self, family):
        """A model of 4 fits says to plot one model of the batch."""
        batched = _batched_plot_model(family)

        message = _assert_fails_displaying_nothing(self, lambda: batched.plot(_CDF))

        self.assertIn("one model of the batch", message)

    @parameterized.named_parameters(*_FAMILIES)
    def test_call_inside_jax_jit_fails_saying_it_needs_concrete_values(self, family):
        """Inside ``jax.jit`` every leaf of the model is a tracer."""
        model = _scenario_model(family)
        jitted = jax.jit(lambda m: m.plot(CopulaPlotOptions.PDF))

        message = _assert_fails_displaying_nothing(self, lambda: jitted(model))

        self.assertIn("jax.jit", message)

    @parameterized.named_parameters(*_FAMILIES)
    def test_marginal_without_coefficients_fails_as_not_fitted(self, family):
        """The marginal's own check raises ``NotFittedError``, and nothing is shown."""
        model = _without_coefficients(_scenario_model(family))

        with (
            mock.patch.object(go.Figure, "show", autospec=True) as show,
            self.assertRaises(NotFittedError) as caught,
        ):
            model.plot(_SAMPLES)

        self.assertIn("fit", str(caught.exception))
        show.assert_not_called()


if __name__ == "__main__":
    absltest.main()
