"""Hypothesis strategies and shared helpers for the property-based tests.

JAX compiles once per array shape and combination of static fields (boundedness,
fit method and number of terms), so strategies draw term counts from a short fixed
list and probabilities as fixed-size grids. Each new shape or term count would cost
a compilation.
"""
# Copyright: Travis Jefferies 2026

import copy
import functools
import json
import math
import operator
import re
from itertools import pairwise
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from hypothesis import assume
from hypothesis import strategies as st
from jax.experimental import checkify
from scipy import stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
    SPTMetalogParameters,
)
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import (
    DEFAULT_TERM_ORDER,
    TermOrder,
    check_feasibility,
    get_engine,
    highest_mode,
)
from metalog_jax.feasibility.a_star import NOT_CERTIFIED_MESSAGE
from metalog_jax.metalog import THETA_3, Metalog, _fit_regression, fit
from metalog_jax.regression.base import RANK_DEFICIENT_MESSAGE
from metalog_jax.utils import (
    DEFAULT_Y,
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
)
from tests.unit.base import saved_metalogs
from tests.unit.copula import saved_models

BOUNDEDNESS = tuple(MetalogBoundedness)
FIT_METHODS = (MetalogFitMethod.Feasible, MetalogFitMethod.OLS, MetalogFitMethod.Lasso)
NUM_TERMS = (3, 5, 7, 9)
SAMPLE_SIZE = 200
GRID_SIZE = 16

COPULA_DIMS = (2, 4)
# Two sizes in neighbouring power-of-two padding bands (256 and 512 rows)
COPULA_SAMPLE_SIZES = (200, 500)
TERM_ORDERS = tuple(TermOrder)
# Gaussian copula correlations: independence, strong positive, negative dependence
DEPENDENCE = (0.0, 0.8, -0.6)
# Student-t copula degrees of freedom: heavy tails, and moderate ones. Both lie on
# the profile likelihood's grid.
STUDENT_T_DF = (3.0, 10.0)
# Rows of a Student-t recovery dataset: enough for the profile likelihood to
# recover nu within sampling error
STUDENT_T_SAMPLE_SIZE = 5000
# Small and large stream IDs, so ID handling is exercised. They stop one below the
# largest stream ID, 2**31 - 1: an empirical beta fit's default row stream ID is
# the largest variable ID plus 1, so it reaches the top of the range, and a fit
# refuses an ID above it.
COPULA_VARIABLE_IDS = (0, 1, 2, 7, 1_000, 65_536, 2**31 - 3, 2**31 - 2)
# The families every copula property runs over, from a fixed list
COPULA_FAMILIES = (CopulaFamily.EMPIRICAL_BETA, CopulaFamily.STUDENT_T)
CONDITION_MODES = tuple(ConditionMode)
# The modes each family conditions on: Student-t takes exact values only, and
# rejects every interval, a whole-line one included
FAMILY_CONDITION_MODES = {
    CopulaFamily.EMPIRICAL_BETA: CONDITION_MODES,
    CopulaFamily.STUDENT_T: (ConditionMode.FREE, ConditionMode.EQUAL),
}
# The modes that leave a variable unconstrained: FREE, and for the empirical beta
# family an interval from -inf to +inf
FAMILY_UNCONSTRAINED_MODES = {
    CopulaFamily.EMPIRICAL_BETA: (ConditionMode.FREE, ConditionMode.INTERVAL),
    CopulaFamily.STUDENT_T: (ConditionMode.FREE,),
}
# Copula-scale levels an EQUAL value sits at: inside the support, out of the tails
CONDITION_VALUE_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
# Copula-scale interval ends, at least 0.2 apart, so no condition is near the
# 1e-300 rejection limit; 0 stands for -inf and 1 for +inf
CONDITION_INTERVAL_LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

# A copula plot compiles anew for each plot type, scale, number of plotted
# variables, resolution, sample size and kind of random source, so each comes
# from a short fixed list.
COPULA_PLOT_TYPES = tuple(CopulaPlotOptions)
# The plot types whose pair panels are drawn on a grid of cells
COPULA_GRID_PLOT_TYPES = (
    CopulaPlotOptions.PDF,
    CopulaPlotOptions.CDF,
    CopulaPlotOptions.SF,
)
COPULA_PLOT_SCALES = tuple(CopulaPlotScale)
# Plotted variables in a pair grid: the fewest a grid takes, and one more, so a
# grid has one pair panel or three
COPULA_PLOT_VARIABLE_COUNTS = (2, 3)
# Cells along each axis of a pair panel: the smallest allowed, and twice it. Both
# are below the default of 32, so a grid stays cheap.
COPULA_PLOT_RESOLUTIONS = (8, 16)
# Samples in a samples view: two sizes in different power-of-two bands, both far
# below the default of 2,000
COPULA_PLOT_SAMPLE_SIZES = (64, 256)
# Axis labels: plain, with spaces and symbols, non-ASCII, and HTML-like text
COPULA_PLOT_LABELS = (
    "x",
    "price ($)",
    "load factor",
    "température",
    "a < b",
    "<b>bold</b>",
)
# The largest seed and HDR coordinate a plot's sampling settings are drawn with;
# the coordinates' range is the one hdr_streams() draws from
MAX_PLOT_SEED = 2**31 - 1
MAX_PLOT_HDR_COORDINATE = 1_000_000


MIRROR_BOUNDEDNESS = {
    MetalogBoundedness.UNBOUNDED: MetalogBoundedness.UNBOUNDED,
    MetalogBoundedness.STRICTLY_LOWER_BOUND: MetalogBoundedness.STRICTLY_UPPER_BOUND,
    MetalogBoundedness.STRICTLY_UPPER_BOUND: MetalogBoundedness.STRICTLY_LOWER_BOUND,
    MetalogBoundedness.BOUNDED: MetalogBoundedness.BOUNDED,
}


def uses_lower(boundedness):
    """Whether the boundedness type has a lower bound."""
    return boundedness in (
        MetalogBoundedness.STRICTLY_LOWER_BOUND,
        MetalogBoundedness.BOUNDED,
    )


def uses_upper(boundedness):
    """Whether the boundedness type has an upper bound."""
    return boundedness in (
        MetalogBoundedness.STRICTLY_UPPER_BOUND,
        MetalogBoundedness.BOUNDED,
    )


def to_unbounded_scale(q, boundedness, lower, upper):
    """Map quantiles to the metalog's unbounded scale (Keelin 2016, Section 4)."""
    q = np.asarray(q, dtype=np.float64)
    if boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
        return np.log(q - lower)
    if boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
        return -np.log(upper - q)
    if boundedness == MetalogBoundedness.BOUNDED:
        return np.log((q - lower) / (upper - q))
    return q


def from_unbounded_scale(z, boundedness, lower, upper):
    """Map values of the unbounded metalog back to the support (Keelin 2016, Section 4)."""
    z = np.asarray(z, dtype=np.float64)
    if boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
        return lower + np.exp(z)
    if boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
        return upper - np.exp(-z)
    if boundedness == MetalogBoundedness.BOUNDED:
        return (lower + upper * np.exp(z)) / (1 + np.exp(z))
    return z


def term_power(j, order=DEFAULT_TERM_ORDER):
    """(power of y - 0.5, whether it multiplies logit(y)) for term j (1-based).

    Both orders start 1, logit(y), (y - 0.5) logit(y), (y - 0.5). Then term j has
    power (j - 1) // 2. Keelin (2016), Definition 1, puts the logit on even terms:
    x^2, x^2 L, x^3, x^3 L, ... The Metalog 2.0 order (Baucells et al. 2025,
    Section 2) puts it on terms 2 and 3 mod 4: x^2, x^2 L, x^3 L, x^3, x^4, ...
    """
    if j <= 4:
        return ((0, False), (0, True), (1, True), (1, False))[j - 1]
    if order == TermOrder.METALOG_2:
        return (j - 1) // 2, j % 4 in (2, 3)
    return ((j - 1) // 2, False) if j % 2 else (j // 2 - 1, True)


def basis(y, num_terms, order=DEFAULT_TERM_ORDER):
    """The metalog basis at y, shape (len(y), num_terms), built in NumPy."""
    y = np.asarray(y, dtype=np.float64)
    logit = np.log(y / (1 - y))
    columns = []
    for j in range(1, num_terms + 1):
        power, with_logit = term_power(j, order)
        columns.append((y - 0.5) ** power * (logit if with_logit else 1.0))
    return np.stack(columns, axis=1)


def s_at_ends(a, order=DEFAULT_TERM_ORDER):
    """s(0) and s(1), the logit polynomial at each end of (0, 1)."""
    ends = [0.0, 0.0]
    for j, coefficient in enumerate(np.asarray(a), start=1):
        power, with_logit = term_power(j, order)
        if with_logit:
            ends[0] += coefficient * (-0.5) ** power
            ends[1] += coefficient * 0.5**power
    return ends


def mirror_coefficients(a, order=DEFAULT_TERM_ORDER):
    """Coefficients of the metalog of -X, whose quantile function is -M(1 - y).

    y -> 1 - y negates y - 0.5 and logit(y), so term j changes sign by
    (-1)^power, and once more for logit terms; the leading minus sign flips them all.
    """
    signs = []
    for j in range(1, len(a) + 1):
        power, with_logit = term_power(j, order)
        signs.append((-1.0) ** (power + 1 + with_logit))
    return jnp.asarray(signs) * jnp.asarray(a)


def mirror_bounds(boundedness, lower, upper):
    """Bounds of -X: (-upper, -lower), with 0 for a bound the mirror doesn't use."""
    mirrored = MIRROR_BOUNDEDNESS[boundedness]
    return (
        -upper if uses_lower(mirrored) else 0.0,
        -lower if uses_upper(mirrored) else 0.0,
    )


def mirror(m):
    """The metalog of -X for a metalog m of X."""
    lower, upper = mirror_bounds(m.boundedness, m.lower_bound, m.upper_bound)
    params = m.metalog_params.replace(
        boundedness=MIRROR_BOUNDEDNESS[m.boundedness],
        lower_bound=lower,
        upper_bound=upper,
    )
    return Metalog(params, mirror_coefficients(m.a, m.term_order))


def feasibility_report(a, order=DEFAULT_TERM_ORDER):
    """check_feasibility's report for the coefficients, written in the term order."""
    a = jnp.asarray(a, dtype=jnp.float64)
    return check_feasibility(get_engine(a.shape[0], order), a)


def highest_density_mode(a):
    """highest_mode's (quantile, probability, found) for unbounded coefficients."""
    a = jnp.asarray(a, dtype=jnp.float64)
    return highest_mode(get_engine(a.shape[0]), a)


def is_certified(a, order=DEFAULT_TERM_ORDER):
    """Whether check_feasibility certifies the coefficients, in the term order."""
    return bool(feasibility_report(a, order).feasible)


def fit_certified(data, params):
    """Fit, replacing an OLS or Lasso fit that isn't certified feasible by Feasible."""
    if params.method != MetalogFitMethod.Feasible:
        try:
            m = fit(data, params)
        except checkify.JaxRuntimeError:  # infeasible on DEFAULT_Y or rank deficient
            m = None
        if m is not None and is_certified(m.a):
            return m
        params = params.replace(method=MetalogFitMethod.Feasible)
    return fit(data, params)


# The certifying steps' error says the model failed the feasibility certificate
# (spec FR-002b)
INFEASIBILITY_MESSAGE = "feasibility certificate"
# A fit raises these for a reason other than infeasibility: a rank-deficient
# basis, a Lasso solve that isn't finite or didn't converge, or a Feasible fit
# whose exchange method stopped. The certification properties are about
# refusals for infeasibility, so they skip them (spec FR-002: certifying adds no
# other reason to refuse a fit).
OTHER_FIT_ERRORS = re.compile(
    "|".join(
        re.escape(message)
        for message in (
            RANK_DEFICIENT_MESSAGE,
            "The Lasso coefficients aren't finite",
            "Lasso stopped after",
            NOT_CERTIFIED_MESSAGE,
        )
    )
)


class FitOutcome(NamedTuple):
    """What one fit did: returned, refused as infeasible, or raised otherwise.

    Attributes:
        kind: "returned", "refused" (raised as infeasible) or "other" (raised
            one of OTHER_FIT_ERRORS).
        a: The coefficients the fit computed: the returned model's, or for a
            refusal those it computed before it refused; None for "other".
        message: The error's message, or "" when the fit returned.
    """

    kind: str
    a: np.ndarray | None
    message: str


def fit_outcome(data, params):
    """Fit, and say whether the fit returned, was refused or raised otherwise.

    A refused fit returns no model, so its coefficients come from
    ``_fit_regression``, the step of ``fit`` that computes them before any
    check; that is the only way to read what a refusal refused.

    Args:
        data: The fit's MetalogInputData.
        params: The fit's MetalogParameters.

    Returns:
        FitOutcome: What the fit did, with its coefficients.
    """
    try:
        metalog = fit(data, params)
    except checkify.JaxRuntimeError as exc:
        if OTHER_FIT_ERRORS.search(str(exc)):
            return FitOutcome("other", None, str(exc))
        refused, _ = _fit_regression(data, params)
        return FitOutcome("refused", np.asarray(refused.a), str(exc))
    return FitOutcome("returned", np.asarray(metalog.a), "")


@st.composite
def probabilities(draw, size=GRID_SIZE):
    """Sorted, distinct probabilities in [0.001, 0.999], at least 0.001 apart.

    One per equal slice of 1..999 thousandths, so they cover both tails without
    the rejections a unique-list strategy needs.
    """
    edges = [i * 999 // size for i in range(size + 1)]
    k = [draw(st.integers(lo + 1, hi)) for lo, hi in pairwise(edges)]
    return jnp.asarray(k, dtype=jnp.float64) / 1000


@st.composite
def hand_set_bounds(draw, boundedness):
    """Bounds for hand-set coefficients; a bound the type doesn't use is 0."""
    lower = draw(st.floats(-10, 10))
    upper = lower + draw(st.floats(0.5, 50))
    if boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
        upper = draw(st.floats(-10, 10))
    return (
        lower if uses_lower(boundedness) else 0.0,
        upper if uses_upper(boundedness) else 0.0,
    )


@st.composite
def three_term_coefficients(draw, boundedness=MetalogBoundedness.UNBOUNDED):
    """Feasible 3-term coefficients: |a3| / a2 < THETA_3 (Keelin 2016, Proposition 2)."""
    if boundedness == MetalogBoundedness.UNBOUNDED:
        a1, a2 = draw(st.floats(-100, 100)), draw(st.floats(0.1, 10))
    else:
        # Keeps |M(y)| below about 22 for y in [0.001, 0.999], so the back-transform
        # stays distinguishable from the bounds in float64
        a1, a2 = draw(st.floats(-3, 3)), draw(st.floats(0.05, 1.5))
    return [a1, a2, draw(st.floats(-0.99, 0.99)) * THETA_3 * a2]


@st.composite
def hand_set_metalogs(draw, boundedness=None):
    """A feasible 3-term Metalog with hand-set coefficients."""
    if boundedness is None:
        boundedness = draw(st.sampled_from(BOUNDEDNESS))
    lower, upper = draw(hand_set_bounds(boundedness))
    params = MetalogParameters(
        boundedness=boundedness,
        method=draw(st.sampled_from(FIT_METHODS)),
        lower_bound=lower,
        upper_bound=upper,
        num_terms=3,
    )
    a = draw(three_term_coefficients(boundedness))
    return Metalog(params, jnp.asarray(a, dtype=jnp.float64))


@st.composite
def samples(draw):
    """Seeded draws from a family below, shifted and scaled.

    Normal, lognormal, gamma, beta, or a two-component normal mixture, whose fits
    can have several modes.
    """
    families = ("normal", "lognormal", "gamma", "beta", "mixture")
    family = draw(st.sampled_from(families))
    shape = draw(st.floats(0, 1))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    if family == "normal":
        x = rng.normal(size=SAMPLE_SIZE)
    elif family == "lognormal":
        x = rng.lognormal(sigma=0.2 + 0.8 * shape, size=SAMPLE_SIZE)
    elif family == "gamma":
        x = rng.gamma(1 + 9 * shape, size=SAMPLE_SIZE)
    elif family == "beta":
        x = rng.beta(1.5 + 4 * shape, 5.5 - 4 * shape, size=SAMPLE_SIZE)
    else:
        second = rng.random(SAMPLE_SIZE) < 0.2 + 0.4 * shape
        x = rng.normal(size=SAMPLE_SIZE) + second * (3 + 3 * shape)
    return draw(st.floats(-50, 50)) + draw(st.floats(0.1, 20)) * x


@st.composite
def bounds_around(draw, boundedness, x):
    """Bounds that contain the data x; a bound the type doesn't use is 0."""
    low, high = float(np.min(x)), float(np.max(x))
    width = high - low
    lower = low - draw(st.floats(0.01, 2)) * width
    upper = high + draw(st.floats(0.01, 2)) * width
    return (
        lower if uses_lower(boundedness) else 0.0,
        upper if uses_upper(boundedness) else 0.0,
    )


@st.composite
def fit_inputs(
    draw, boundedness=None, method=None, num_terms=None, term_counts=NUM_TERMS
):
    """Input data from samples() and parameters whose bounds contain it."""
    if boundedness is None:
        boundedness = draw(st.sampled_from(BOUNDEDNESS))
    if method is None:
        method = draw(st.sampled_from(FIT_METHODS))
    if num_terms is None:
        num_terms = draw(st.sampled_from(term_counts))
    x = draw(samples())
    lower, upper = draw(bounds_around(boundedness, x))
    params = MetalogParameters(
        boundedness=boundedness,
        method=method,
        lower_bound=lower,
        upper_bound=upper,
        num_terms=num_terms,
    )
    data = MetalogInputData.from_values(
        jnp.asarray(x), DEFAULT_Y, precomputed_quantiles=False
    )
    return data, params


@st.composite
def fitted_metalogs(draw, boundedness=None, term_counts=NUM_TERMS):
    """A fitted Metalog: Feasible, or an OLS or Lasso fit certified feasible."""
    return fit_certified(*draw(fit_inputs(boundedness, term_counts=term_counts)))


def metalogs(boundedness=None, term_counts=NUM_TERMS):
    """Hand-set 3-term or fitted metalogs (shrinking prefers hand-set).

    Hand-set metalogs have 3 terms, so they're drawn only when 3 is a term count.
    """
    fitted = fitted_metalogs(boundedness, term_counts)
    if 3 not in term_counts:
        return fitted
    return st.one_of(hand_set_metalogs(boundedness), fitted)


@st.composite
def coefficient_pairs(draw):
    """Two certified-feasible coefficient vectors with the same number of terms."""
    k = draw(st.sampled_from(NUM_TERMS))
    return tuple(draw(metalogs(term_counts=(k,))).a for _ in range(2))


@st.composite
def low_order_unbounded_metalogs(draw):
    """Feasible unbounded 3- or 4-term metalogs, whose mode has a closed form.

    For 4 terms, feasibility is |a3| < 2 a2 and a4 >= a3 ln((2 a2 + a3) /
    (2 a2 - a3)) - 4 a2 (Baucells et al. 2025, Proposition 6).
    """
    a = draw(three_term_coefficients())
    if draw(st.booleans()):
        a2 = a[1]
        a3 = draw(st.floats(-0.95, 0.95)) * 2 * a2
        floor = a3 * np.log((2 * a2 + a3) / (2 * a2 - a3)) - 4 * a2
        a = [a[0], a2, a3, floor + draw(st.floats(0.01, 5)) * a2]
    params = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.OLS,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=len(a),
    )
    return Metalog(params, jnp.asarray(a, dtype=jnp.float64))


@st.composite
def coefficient_vectors(draw):
    """Coefficients on both sides of the feasibility boundary, 3 to 9 terms.

    a2 = 1 sets the scale (feasibility is scale-free), and the higher terms have a
    spread from 0.01 to 10: small spreads are feasible and large ones mostly not.
    """
    k = draw(st.sampled_from((3, 4, 5, 6, 7, 8, 9)))
    # A power of 10 times a factor, so every decade is drawn as often
    spread = 10 ** draw(st.integers(-2, 0)) * draw(st.floats(1, 10))
    rest = draw(st.lists(st.floats(-1, 1), min_size=k - 2, max_size=k - 2))
    return np.array([draw(st.floats(-10, 10)), 1.0, *(spread * np.array(rest))])


@st.composite
def printable_metalogs(draw):
    """A Metalog of any boundedness with coefficient_vectors(), feasible or not."""
    boundedness = draw(st.sampled_from(BOUNDEDNESS))
    lower, upper = draw(hand_set_bounds(boundedness))
    a = draw(coefficient_vectors())
    params = MetalogParameters(
        boundedness=boundedness,
        method=draw(st.sampled_from(FIT_METHODS)),
        lower_bound=lower,
        upper_bound=upper,
        num_terms=len(a),
    )
    return Metalog(params, jnp.asarray(a, dtype=jnp.float64))


@st.composite
def metalog_batches(draw, size=3, term_counts=NUM_TERMS):
    """Fitted metalogs for jax.vmap: shared static fields, different data and bounds."""
    boundedness = draw(st.sampled_from(BOUNDEDNESS))
    method = draw(st.sampled_from(FIT_METHODS))
    num_terms = draw(st.sampled_from(term_counts))
    inputs = [draw(fit_inputs(boundedness, method, num_terms)) for _ in range(size)]
    models = [fit_certified(data, params) for data, params in inputs]
    if len({m.method for m in models}) > 1:
        # A fallback to Feasible changed the static fields, so refit them all
        feasible = MetalogFitMethod.Feasible
        models = [fit(data, params.replace(method=feasible)) for data, params in inputs]
    return models


@st.composite
def sample_batches(draw, size=3, term_counts=NUM_TERMS):
    """Raw samples for jax.vmap, shape (size, SAMPLE_SIZE), and parameters for all."""
    boundedness = draw(st.sampled_from(BOUNDEDNESS))
    x = np.stack([draw(samples()) for _ in range(size)])
    lower, upper = draw(bounds_around(boundedness, x))
    params = MetalogParameters(
        boundedness=boundedness,
        method=draw(st.sampled_from(FIT_METHODS)),
        lower_bound=lower,
        upper_bound=upper,
        num_terms=draw(st.sampled_from(term_counts)),
    )
    return x, params


def alphas():
    """SPT alphas in [0.01, 0.45], on a 0.01 grid so data can hit the quantiles."""
    return st.integers(1, 45).map(lambda j: j / 100)


@st.composite
def spt_triplets(draw, boundedness=None, feasible=False):
    """An SPT triplet and its parameters, drawn on the metalog's unbounded scale.

    The median's position r between the outer quantiles on that scale decides
    feasibility: k_alpha < r < 1 - k_alpha (Keelin 2016, Propositions 2-4). r spans
    (0, 1), so feasible and infeasible triplets are both drawn; ``feasible=True``
    keeps r inside the feasible range, away from its edges.
    """
    if boundedness is None:
        boundedness = draw(st.sampled_from(BOUNDEDNESS))
    alpha = draw(alphas())
    lower, upper = draw(hand_set_bounds(boundedness))
    if boundedness == MetalogBoundedness.UNBOUNDED:
        z0, width = draw(st.floats(-100, 100)), draw(st.floats(0.01, 100))
    else:
        z0, width = draw(st.floats(-4, 2)), draw(st.floats(0.05, 4))
    if feasible:
        k_alpha = 0.5 * (1 - THETA_3 * (0.5 - alpha))
        r = k_alpha + draw(st.floats(0.01, 0.99)) * (1 - 2 * k_alpha)
    else:
        r = draw(st.floats(0.001, 0.999))
    z = np.array([z0, z0 + r * width, z0 + width])
    params = SPTMetalogParameters(
        boundedness=boundedness, alpha=alpha, lower_bound=lower, upper_bound=upper
    )
    return from_unbounded_scale(z, boundedness, lower, upper), params


@st.composite
def spt_out_of_bounds_triplets(draw):
    """An SPT triplet with a quantile at or beyond a bound its parameters use."""
    boundedness = draw(st.sampled_from(BOUNDEDNESS[1:]))
    q, params = draw(spt_triplets(boundedness))
    sides = [
        side
        for side, used in (("lower", uses_lower), ("upper", uses_upper))
        if used(boundedness)
    ]
    t = draw(st.floats(0, 0.99)) * (q[2] - q[0])
    if draw(st.sampled_from(sides)) == "lower":
        return q, params.replace(lower_bound=float(q[0] + t))
    return q, params.replace(upper_bound=float(q[2] - t))


@st.composite
def grid_datasets(draw, size=20):
    """Lognormal or gamma quantiles at a size-point grid of probabilities.

    Neither family is a metalog, so no fitted quantile ties with the data and
    rounding can't change a KS distance.
    """
    y = draw(probabilities(size))
    shape = draw(st.floats(0.2, 1))
    if draw(st.booleans()):
        x = stats.lognorm(s=shape).ppf(np.asarray(y))
    else:
        x = stats.gamma(a=1 + 9 * shape).ppf(np.asarray(y))
    return draw(st.floats(-50, 50)) + draw(st.floats(0.1, 20)) * x, y


@st.composite
def hdr_streams(draw):
    """A stream of n HDR draws, a split point 0 < k < n, and the other HDR fields."""
    n = draw(st.integers(2, 30))
    k = draw(st.integers(1, n - 1))
    fields = ("variable", "entity", "time", "agent")
    return n, k, {name: draw(st.integers(0, 1_000_000)) for name in fields}


class CopulaDataset(NamedTuple):
    """One draw of copula_datasets() or tied_copula_datasets(): data and settings.

    Attributes:
        data: Shape (n, d) float64 sample: tie-free in every column from
            copula_datasets(), with ties in every column from
            tied_copula_datasets().
        boundedness: Each column's MetalogBoundedness, length d.
        lower_bounds: Each column's lower bound; 0 where the type doesn't use it.
        upper_bounds: Each column's upper bound; 0 where the type doesn't use it.
        term_order: The TermOrder shared by every marginal.
        variable_ids: d distinct non-negative stream IDs, in column order.
        correlation: The (d, d) Gaussian copula correlation the data was drawn from.
    """

    data: np.ndarray
    boundedness: tuple[MetalogBoundedness, ...]
    lower_bounds: tuple[float, ...]
    upper_bounds: tuple[float, ...]
    term_order: TermOrder
    variable_ids: tuple[int, ...]
    correlation: np.ndarray


# Fixed supports: exp onto (0, inf), -exp onto (-inf, 0), the logistic onto (0, 1)
SUPPORT_BOUNDS = {
    MetalogBoundedness.UNBOUNDED: (0.0, 0.0),
    MetalogBoundedness.STRICTLY_LOWER_BOUND: (0.0, 0.0),
    MetalogBoundedness.STRICTLY_UPPER_BOUND: (0.0, 0.0),
    MetalogBoundedness.BOUNDED: (0.0, 1.0),
}


def dependence_correlation(dim, rho):
    """The (dim, dim) Gaussian copula correlation for one DEPENDENCE level.

    A non-negative rho goes on every off-diagonal entry. A negative rho goes only
    on the pairs (0, 1), (2, 3), ..., with 0 elsewhere: equicorrelation is positive
    definite only for rho > -1 / (dim - 1), which -0.6 breaks at dim = 4, while the
    block-diagonal matrix has eigenvalues 1 +- rho.

    Args:
        dim: Number of variables.
        rho: Correlation, one of DEPENDENCE.

    Returns:
        The positive definite correlation matrix, float64.
    """
    if rho >= 0:
        return (1 - rho) * np.eye(dim) + rho * np.ones((dim, dim))
    correlation = np.eye(dim)
    for j in range(0, dim - 1, 2):
        correlation[j, j + 1] = correlation[j + 1, j] = rho
    return correlation


def gaussian_kendall_tau(correlation):
    """Kendall's tau of a Gaussian copula, (2 / pi) arcsin(rho), elementwise.

    Args:
        correlation: Correlation matrix or entries.

    Returns:
        The population Kendall's tau for each entry.
    """
    return 2 / np.pi * np.arcsin(correlation)


def to_support(z, boundedness):
    """Map standard normal draws onto the support SUPPORT_BOUNDS gives the type.

    Args:
        z: Standard normal draws.
        boundedness: The column's MetalogBoundedness.

    Returns:
        A strictly increasing transform of z inside the support.
    """
    if boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
        return np.exp(z)
    if boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
        return -np.exp(-z)
    if boundedness == MetalogBoundedness.BOUNDED:
        return 1 / (1 + np.exp(-z))
    return z


def is_tie_free(data):
    """Whether no column of the (n, d) data repeats a value."""
    return all(np.unique(column).size == column.size for column in data.T)


@st.composite
def copula_variable_ids(draw, dim):
    """Distinct IDs from COPULA_VARIABLE_IDS, dim of them, in a drawn order."""
    return tuple(draw(st.permutations(COPULA_VARIABLE_IDS))[:dim])


@st.composite
def copula_datasets(draw, dim=None, num_rows=None, dependence=None, boundedness=None):
    """Seeded Gaussian copula data with per-column metalog settings and stream IDs.

    Draws n rows from a Gaussian copula with dependence_correlation(), then maps
    each column onto the support of its own boundedness by a strictly increasing
    transform, so the copula (and Kendall's tau) is the Gaussian one. Continuous
    draws are tie-free with probability 1, and a draw with a tie is rejected, so
    the uniform-margin check scoped to tie-free data always applies.

    Args:
        draw: Hypothesis's draw function.
        dim: Number of variables, or None to draw from COPULA_DIMS; ignored when
            boundedness is given.
        num_rows: Number of rows, or None to draw from COPULA_SAMPLE_SIZES.
        dependence: Correlation, or None to draw from DEPENDENCE.
        boundedness: Each column's MetalogBoundedness, or None to draw each from
            BOUNDEDNESS. A fixed mix keeps the marginals' static fields fixed.

    Returns:
        A CopulaDataset.
    """
    if boundedness is not None:
        dim = len(boundedness)
    elif dim is None:
        dim = draw(st.sampled_from(COPULA_DIMS))
    if num_rows is None:
        num_rows = draw(st.sampled_from(COPULA_SAMPLE_SIZES))
    if dependence is None:
        dependence = draw(st.sampled_from(DEPENDENCE))
    if boundedness is None:
        boundedness = tuple(draw(st.sampled_from(BOUNDEDNESS)) for _ in range(dim))
    correlation = dependence_correlation(dim, dependence)
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    z = rng.multivariate_normal(np.zeros(dim), correlation, size=num_rows)
    data = np.column_stack([to_support(z[:, j], b) for j, b in enumerate(boundedness)])
    assume(is_tie_free(data))
    return CopulaDataset(
        data=data,
        boundedness=boundedness,
        lower_bounds=tuple(SUPPORT_BOUNDS[b][0] for b in boundedness),
        upper_bounds=tuple(SUPPORT_BOUNDS[b][1] for b in boundedness),
        term_order=draw(st.sampled_from(TERM_ORDERS)),
        variable_ids=draw(copula_variable_ids(dim)),
        correlation=correlation,
    )


class CopulaCondition(NamedTuple):
    """One draw of copula_conditions(): a mode and two copula-scale levels each.

    The levels are on the copula scale, so a test maps them onto each variable's
    scale through its fitted marginal's ppf, with level 0 as -inf and 1 as +inf.

    Attributes:
        modes: Each variable's ConditionMode, length d.
        lower_levels: The EQUAL value's level, the INTERVAL's lower end, or 0
            (ignored) for FREE.
        upper_levels: The INTERVAL's upper end, or the lower level (EQUAL) or 1
            (FREE), both ignored.
    """

    modes: tuple[ConditionMode, ...]
    lower_levels: tuple[float, ...]
    upper_levels: tuple[float, ...]


@st.composite
def copula_condition_levels(draw, mode):
    """The (lower, upper) copula-scale levels of one variable's condition.

    Args:
        draw: Hypothesis's draw function.
        mode: The variable's ConditionMode.

    Returns:
        tuple[float, float]: An EQUAL value's level twice, an INTERVAL's two
            distinct ends in order, or (0, 1) for FREE.
    """
    if mode == ConditionMode.EQUAL:
        level = draw(st.sampled_from(CONDITION_VALUE_LEVELS))
        return level, level
    if mode == ConditionMode.INTERVAL:
        ends = draw(
            st.lists(
                st.sampled_from(CONDITION_INTERVAL_LEVELS),
                min_size=2,
                max_size=2,
                unique=True,
            )
        )
        return min(ends), max(ends)
    return CONDITION_INTERVAL_LEVELS[0], CONDITION_INTERVAL_LEVELS[-1]


@st.composite
def copula_conditions(draw, dim, modes=CONDITION_MODES):
    """A condition on dim variables, any mix of the given modes.

    Args:
        draw: Hypothesis's draw function.
        dim: Number of variables d.
        modes: The ConditionModes to draw from; FAMILY_CONDITION_MODES gives the
            ones each family accepts.

    Returns:
        A CopulaCondition.
    """
    modes = tuple(draw(st.sampled_from(modes)) for _ in range(dim))
    levels = [draw(copula_condition_levels(mode)) for mode in modes]
    return CopulaCondition(
        modes=modes,
        lower_levels=tuple(lower for lower, _ in levels),
        upper_levels=tuple(upper for _, upper in levels),
    )


def copula_families():
    """A copula family from COPULA_FAMILIES (shrinking prefers empirical beta)."""
    return st.sampled_from(COPULA_FAMILIES)


class StudentTCopulaDataset(NamedTuple):
    """One draw of student_t_copula_datasets(): data and the parameters behind it.

    Attributes:
        data: Shape (STUDENT_T_SAMPLE_SIZE, d) float64 multivariate t sample.
        correlation: The (d, d) correlation matrix the data was drawn with.
        df: The degrees of freedom the data was drawn with.
    """

    data: np.ndarray
    correlation: np.ndarray
    df: float


@st.composite
def student_t_copula_datasets(draw, dim=None, dependence=None, df=None):
    """Seeded multivariate t data with a known correlation and degrees of freedom.

    The rows come from ``scipy.stats.multivariate_t`` with a zero location, so
    their copula is the Student-t copula with the same correlation and degrees
    of freedom (Demarta & McNeil 2005). The margins are t, on the real line.

    Args:
        draw: Hypothesis's draw function.
        dim: Number of variables, or None to draw from COPULA_DIMS.
        dependence: Correlation, or None to draw from DEPENDENCE.
        df: Degrees of freedom, or None to draw from STUDENT_T_DF.

    Returns:
        A StudentTCopulaDataset.
    """
    dim = draw(st.sampled_from(COPULA_DIMS)) if dim is None else dim
    if dependence is None:
        dependence = draw(st.sampled_from(DEPENDENCE))
    df = draw(st.sampled_from(STUDENT_T_DF)) if df is None else df
    correlation = dependence_correlation(dim, dependence)
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    data = stats.multivariate_t(np.zeros(dim), correlation, df=df).rvs(
        size=STUDENT_T_SAMPLE_SIZE, random_state=rng
    )
    return StudentTCopulaDataset(data=data, correlation=correlation, df=df)


def copula_plot_types(plot_types=COPULA_PLOT_TYPES):
    """A copula plot type from the given ones (every type by default).

    Args:
        plot_types: The CopulaPlotOptions to draw from; COPULA_GRID_PLOT_TYPES
            gives the views drawn on a grid of cells.

    Returns:
        A strategy of CopulaPlotOptions members.
    """
    return st.sampled_from(plot_types)


def copula_plot_scales():
    """A copula plot scale from COPULA_PLOT_SCALES (shrinking prefers DATA)."""
    return st.sampled_from(COPULA_PLOT_SCALES)


@st.composite
def copula_plot_variables(draw, dim, counts=COPULA_PLOT_VARIABLE_COUNTS):
    """Distinct column positions to plot, in a drawn order.

    The order is drawn too, so a selection need not be increasing.

    Args:
        draw: Hypothesis's draw function.
        dim: Number of variables d of the model.
        counts: The numbers of plotted variables to draw from; those above dim
            are left out.

    Returns:
        tuple[int, ...]: The positions, each from 0 to dim - 1.
    """
    count = draw(st.sampled_from([count for count in counts if count <= dim]))
    return tuple(draw(st.permutations(range(dim)))[:count])


@st.composite
def copula_plot_labels(draw, count):
    """Labels for count plotted variables, or None for the default labels.

    Args:
        draw: Hypothesis's draw function.
        count: Number of plotted variables, at most len(COPULA_PLOT_LABELS).

    Returns:
        tuple[str, ...] | None: count distinct labels from COPULA_PLOT_LABELS in
            a drawn order, or None (which shrinking prefers).
    """
    if not draw(st.booleans()):
        return None
    return tuple(draw(st.permutations(COPULA_PLOT_LABELS))[:count])


def copula_plot_resolutions():
    """A pair panel's resolution from COPULA_PLOT_RESOLUTIONS."""
    return st.sampled_from(COPULA_PLOT_RESOLUTIONS)


@st.composite
def copula_plot_sampling(draw):
    """Sampling settings for a samples view, from either random source.

    Args:
        draw: Hypothesis's draw function.

    Returns:
        MetalogRandomVariableParameters: A size from COPULA_PLOT_SAMPLE_SIZES,
            drawn from jax.random with a drawn seed (which shrinking prefers) or
            from the HDR generator with drawn trial, entity, time and agent.
    """
    size = draw(st.sampled_from(COPULA_PLOT_SAMPLE_SIZES))
    if draw(st.booleans()):
        coordinate = st.integers(0, MAX_PLOT_HDR_COORDINATE)
        prng_params = HDRPRNGParameters(
            # trial starts at 1, the least HDRPRNGParameters accepts
            trial=draw(st.integers(1, MAX_PLOT_HDR_COORDINATE)),
            entity=draw(coordinate),
            time=draw(coordinate),
            agent=draw(coordinate),
        )
    else:
        seed = draw(st.integers(0, MAX_PLOT_SEED))
        prng_params = JaxUniformDistributionParameters(seed=seed)
    return MetalogRandomVariableParameters(prng_params=prng_params, size=size)


# The term counts an edge-zero property may ask for: 6 to 9 at the full example
# count, 4, 5 and 16 at the reduced count, 20 and 30 in the local validation run
# (spec SC-001)
EDGE_ZERO_TERM_COUNTS = (4, 5, 6, 7, 8, 9, 16, 20, 30)
# Vectors per example: 50 examples of 40 give SC-001's 2,000
EDGE_ZERO_BATCH_SIZE = 40
# Coefficients are integers in [-EDGE_ZERO_NUMERATOR_MAX, EDGE_ZERO_NUMERATOR_MAX]
# over EDGE_ZERO_DENOMINATOR, so in [-1, 1] on a 1/64 grid. Times (+-1/2)^p for p up
# to 14 (30 terms), every product and partial sum is a multiple of 2^-20 below 2^5
# in size, which float64 holds exactly, so s(edge) is computed without rounding.
EDGE_ZERO_NUMERATOR_MAX = 64
EDGE_ZERO_DENOMINATOR = 64
# The largest seed of the generator that draws a batch's coefficients: the 32-bit
# range samples() and copula_datasets() seed from
MAX_EDGE_ZERO_SEED = 2**32 - 1


class EdgeZeroBatch(NamedTuple):
    """One draw of edge_zero_coefficients(): coefficient vectors with an edge zero.

    Every vector's scale polynomial s, the polynomial that multiplies logit(y), is
    zero at the same edge: exactly, or moved from 0 by one rounding step of the
    vector's size (its largest absolute coefficient). The step is
    ``np.spacing(size)``, 2^-52 to 2^-53 times the size, far inside the 1e-12 band
    of an edge zero (spec Terms); its sign is drawn for each vector. Evaluated in
    float64 in another order, such an edge value may round to 0 or to a few steps,
    which is the case the certificate must also get right. Each vector's logit part
    is nonzero, and the batch is drawn broadly: some vectors are feasible and some
    not.

    Attributes:
        coefficients: Shape (EDGE_ZERO_BATCH_SIZE, num_terms) float64 coefficients.
        num_terms: Number of terms k, one of the strategy's term counts.
        term_order: The TermOrder the coefficients are written in.
        edge: The probability at which s is zero, 0 or 1.
        exact: Whether s(edge) is exactly 0 (else it is zero to within rounding).
    """

    coefficients: np.ndarray
    num_terms: int
    term_order: TermOrder
    edge: int
    exact: bool


def logit_powers(num_terms, order):
    """Coefficient positions of the scale polynomial s, indexed by power of y - 0.5.

    Args:
        num_terms: Number of metalog terms k.
        order: The TermOrder.

    Returns:
        list[int]: The 0-based position in the coefficient vector of the
            coefficient of (y - 0.5)^p logit(y), for p = 0, 1, ...
    """
    positions = {}
    for j in range(1, num_terms + 1):
        power, with_logit = term_power(j, order)
        if with_logit:
            positions[power] = j - 1
    return [positions[p] for p in range(len(positions))]


def force_edge_zero(numerators, order, edge):
    """Dyadic coefficients from integer numerators, with s(edge) exactly 0.

    The coefficient of logit(y) itself (power 0) is solved for: at the edge,
    y - 0.5 is -1/2 or 1/2, so it is minus the other s coefficients times
    (-+1/2)^p. Every number involved is dyadic and small, so the sum is exact.

    Args:
        numerators: Shape (n, k) integer numerators over EDGE_ZERO_DENOMINATOR.
        order: The TermOrder.
        edge: The probability, 0 or 1, at which s is to be zero.

    Returns:
        Shape (n, k) float64 coefficients.
    """
    a = numerators / EDGE_ZERO_DENOMINATOR
    positions = logit_powers(a.shape[1], order)
    x = edge - 0.5
    higher = sum(a[:, ix] * x**p for p, ix in enumerate(positions) if p > 0)
    a[:, positions[0]] = -higher
    return a


@st.composite
def _edge_zero_batches(draw, term_counts):
    """EdgeZeroBatch draws with a term count from term_counts (see the wrapper)."""
    num_terms = draw(st.sampled_from(term_counts))
    order = draw(st.sampled_from(TERM_ORDERS))
    edge = draw(st.sampled_from((0, 1)))
    exact = draw(st.booleans())
    rng = np.random.default_rng(draw(st.integers(0, MAX_EDGE_ZERO_SEED)))
    shape = (EDGE_ZERO_BATCH_SIZE, num_terms)
    numerators = rng.integers(
        -EDGE_ZERO_NUMERATOR_MAX, EDGE_ZERO_NUMERATOR_MAX, size=shape, endpoint=True
    )
    # A nonzero coefficient of (y - 0.5) logit(y) keeps s from vanishing everywhere
    positions = logit_powers(num_terms, order)
    magnitude = rng.integers(1, EDGE_ZERO_NUMERATOR_MAX, size=shape[0], endpoint=True)
    numerators[:, positions[1]] = magnitude * rng.choice((-1, 1), size=shape[0])
    a = force_edge_zero(numerators, order, edge)
    if not exact:
        step = np.spacing(np.max(np.abs(a), axis=1))
        a[:, positions[0]] += rng.choice((-1, 1), size=shape[0]) * step
    return EdgeZeroBatch(
        coefficients=a, num_terms=num_terms, term_order=order, edge=edge, exact=exact
    )


def edge_zero_coefficients(term_counts):
    """Batches of coefficient vectors whose scale polynomial is zero at an edge.

    Draws the term count from term_counts, the term order from TERM_ORDERS, the
    edge (probability 0 or 1), and whether the edge value is exactly zero or zero
    to within rounding; see EdgeZeroBatch. The coefficients come from a seeded
    generator, so a batch of 40 vectors costs a handful of Hypothesis draws, and
    each term count is one array shape.

    Args:
        term_counts: The term counts to draw from, each in EDGE_ZERO_TERM_COUNTS;
            a property passes only the counts it states.

    Returns:
        A strategy of EdgeZeroBatch.

    Raises:
        ValueError: If term_counts is empty or holds a count outside
            EDGE_ZERO_TERM_COUNTS.
    """
    term_counts = tuple(term_counts)
    unknown = sorted(set(term_counts) - set(EDGE_ZERO_TERM_COUNTS))
    if not term_counts or unknown:
        msg = (
            f"term_counts must be a nonempty selection of {EDGE_ZERO_TERM_COUNTS}; "
            f"got {term_counts}"
        )
        raise ValueError(msg)
    return _edge_zero_batches(term_counts)


# The 3- and 4-term closed forms of P-F2 and P-F3 (Baucells et al. 2025,
# Proposition 6). Both closed forms are scale-free in a2, so |a2| spans six
# decades, and a2 takes either sign: a2 < 0 is never feasible. a1 is a shift,
# which feasibility ignores. For 4 terms a3 / |a2| spans the tails' boundary
# |a3| = 2 a2 with room on the far side.
A1_RANGE = (-10.0, 10.0)
A2_SIZE_RANGE = (1e-3, 1e3)
FOUR_TERM_RATIO_RANGE = (-2.5, 2.5)
# A drawn point sits 10**e times |a2| from the boundary, on a drawn side, with
# each decade of that distance drawn as often: from near the properties' boundary
# band (a relative width of 1e-6) up to THETA_3, so that a 3-term ratio |a3| / a2
# spans 0 to 2 THETA_3
BOUNDARY_DISTANCE_EXPONENTS = (-5.0, float(np.log10(THETA_3)))
_BOUNDARY_DISTANCES = st.floats(*BOUNDARY_DISTANCE_EXPONENTS).map(
    functools.partial(pow, 10.0)
)
SIGNED_BOUNDARY_DISTANCES = st.one_of(
    _BOUNDARY_DISTANCES, _BOUNDARY_DISTANCES.map(operator.neg)
)
SIGNED_A2 = st.one_of(
    st.floats(*A2_SIZE_RANGE), st.floats(*A2_SIZE_RANGE).map(operator.neg)
)


# Heavy-tailed samples (data-model.md, Generated input families): data whose
# least-squares and Lasso fits can pass the grid check on DEFAULT_Y and still
# decrease beyond it, the fits defect D2 of the property-contracts spec returned.
# One sample size, so every fit compiles one shape; 200 rows put the empirical
# quantiles at 0.001 and 0.999 on the extreme draws. On the code before every fit
# was certified, a search of these families at shape 0, seeds 0 to 4, every
# boundedness type, term order and term count here, found 64 of the 516 OLS and
# Lasso fits that returned not certified.
HEAVY_TAILED_FAMILIES = ("student_t", "lognormal", "mixture")
HEAVY_TAILED_SAMPLE_SIZE = 200
# Datasets per example, each fitted by OLS and by Lasso: 8 fits per example, so
# the reduced count's 10 examples give SC-002's 80
HEAVY_TAILED_DATASETS = 4
HEAVY_TAILED_TERMS = (6, 8, 10, 12)
HEAVY_TAILED_METHODS = (MetalogFitMethod.OLS, MetalogFitMethod.Lasso)
# Student-t with 2 degrees of freedom: infinite variance (research.md, R10)
HEAVY_TAILED_DF = 2.0
# A drawn shape in [0, 1] sets each family's other parameters: the lognormal's
# sigma from 1 to 2, and the mixture's wide component, a centred normal of scale
# 5 to 20 drawn with probability 0.05 to 0.2, beside a standard normal
LOGNORMAL_SIGMA_RANGE = (1.0, 2.0)
MIXTURE_WEIGHT_RANGE = (0.05, 0.2)
MIXTURE_SCALE_RANGE = (5.0, 20.0)
# The largest seed of the generator that draws a dataset: the 32-bit range
# samples() and copula_datasets() seed from
MAX_HEAVY_TAILED_SEED = 2**32 - 1


def _in_range(bounds, shape):
    """The point a fraction shape of the way from bounds[0] to bounds[1]."""
    low, high = bounds
    return low + shape * (high - low)


def heavy_tailed_values(family, seed, shape, size=HEAVY_TAILED_SAMPLE_SIZE):
    """Seeded heavy-tailed draws: the data heavy_tailed_samples() fits.

    A fixed case names its data by these arguments, so a regression test holds
    the same values the property drew.

    Args:
        family: One of HEAVY_TAILED_FAMILIES.
        seed: The NumPy generator's seed.
        shape: In [0, 1]; sets the lognormal's sigma and the mixture's weight
            and scale (ignored for the Student-t).
        size: Number of draws.

    Returns:
        np.ndarray: size float64 draws.

    Raises:
        ValueError: If family isn't one of HEAVY_TAILED_FAMILIES.
    """
    rng = np.random.default_rng(seed)
    if family == "student_t":
        return rng.standard_t(HEAVY_TAILED_DF, size=size)
    if family == "lognormal":
        return rng.lognormal(sigma=_in_range(LOGNORMAL_SIGMA_RANGE, shape), size=size)
    if family == "mixture":
        wide = rng.random(size) < _in_range(MIXTURE_WEIGHT_RANGE, shape)
        scale = _in_range(MIXTURE_SCALE_RANGE, shape)
        return np.where(wide, scale * rng.normal(size=size), rng.normal(size=size))
    msg = f"family must be one of {HEAVY_TAILED_FAMILIES}; got {family!r}"
    raise ValueError(msg)


class HeavyTailedSamples(NamedTuple):
    """One draw of heavy_tailed_samples(): datasets with shared fit settings.

    The static fields (boundedness, number of terms, term order) are shared, so
    the datasets' fits by one method compile once; each dataset has its own
    family, data and bounds, which are traced.

    Attributes:
        samples: Shape (HEAVY_TAILED_DATASETS, HEAVY_TAILED_SAMPLE_SIZE) draws.
        families: Each dataset's family, from HEAVY_TAILED_FAMILIES.
        seeds: Each dataset's seed, as heavy_tailed_values() takes it.
        shapes: Each dataset's shape, as heavy_tailed_values() takes it.
        boundedness: The MetalogBoundedness of every fit.
        lower_bounds: Each dataset's lower bound; 0 where the type doesn't use it.
        upper_bounds: Each dataset's upper bound; 0 where the type doesn't use it.
        num_terms: The number of terms of every fit, from HEAVY_TAILED_TERMS.
        term_order: The TermOrder of every fit.
    """

    samples: np.ndarray
    families: tuple[str, ...]
    seeds: tuple[int, ...]
    shapes: tuple[float, ...]
    boundedness: MetalogBoundedness
    lower_bounds: tuple[float, ...]
    upper_bounds: tuple[float, ...]
    num_terms: int
    term_order: TermOrder

    def fit_inputs(self, method):
        """Each dataset's fit input, as fit() takes it, for one fit method.

        Args:
            method: The MetalogFitMethod of every fit.

        Returns:
            list[tuple[MetalogInputData, MetalogParameters]]: One (data, params)
                pair per dataset, the data being its samples at DEFAULT_Y.
        """
        inputs = []
        for x, lower, upper in zip(
            self.samples, self.lower_bounds, self.upper_bounds, strict=True
        ):
            params = MetalogParameters(
                boundedness=self.boundedness,
                method=method,
                lower_bound=lower,
                upper_bound=upper,
                num_terms=self.num_terms,
                term_order=self.term_order,
            )
            data = MetalogInputData.from_values(
                jnp.asarray(x), DEFAULT_Y, precomputed_quantiles=False
            )
            inputs.append((data, params))
        return inputs


@st.composite
def heavy_tailed_samples(draw):
    """Heavy-tailed datasets for the certification properties (FR-047).

    Draws the boundedness from BOUNDEDNESS, the number of terms from
    HEAVY_TAILED_TERMS and the term order from TERM_ORDERS, all shared, then
    HEAVY_TAILED_DATASETS datasets, each with its own family, shape, seed and
    bounds that contain it (bounds_around). The draws come from
    heavy_tailed_values(), so a dataset costs a handful of Hypothesis draws.

    Args:
        draw: Hypothesis's draw function.

    Returns:
        HeavyTailedSamples: The datasets and their fit settings.
    """
    boundedness = draw(st.sampled_from(BOUNDEDNESS))
    num_terms = draw(st.sampled_from(HEAVY_TAILED_TERMS))
    term_order = draw(st.sampled_from(TERM_ORDERS))
    families, seeds, shapes, samples, lower_bounds, upper_bounds = (
        [] for _ in range(6)
    )
    for _ in range(HEAVY_TAILED_DATASETS):
        family = draw(st.sampled_from(HEAVY_TAILED_FAMILIES))
        shape = draw(st.floats(0, 1))
        seed = draw(st.integers(0, MAX_HEAVY_TAILED_SEED))
        x = heavy_tailed_values(family, seed, shape)
        lower, upper = draw(bounds_around(boundedness, x))
        families.append(family)
        seeds.append(seed)
        shapes.append(shape)
        samples.append(x)
        lower_bounds.append(lower)
        upper_bounds.append(upper)
    return HeavyTailedSamples(
        samples=np.stack(samples),
        families=tuple(families),
        seeds=tuple(seeds),
        shapes=tuple(shapes),
        boundedness=boundedness,
        lower_bounds=tuple(lower_bounds),
        upper_bounds=tuple(upper_bounds),
        num_terms=num_terms,
        term_order=term_order,
    )


# Marginal entries for a joint-model fit (data-model.md, Generated input
# families, "Marginal entries"): fit settings, three-quantile settings, or a
# metalog already fitted to the column
MARGINAL_ENTRY_KINDS = ("fit", "three_quantile", "fitted")
# The kind of the heavy-tailed column some draws hold: least-squares or Lasso fit
# settings on heavy-tailed data, so that some marginals are ones the certificate
# rejects
HEAVY_TAILED_ENTRY_KIND = "heavy_tailed"
# Seven terms for the ordinary columns, as the copula properties fit, so the two
# term orders span different functions; one count bounds compilation
MARGINAL_ENTRY_TERMS = 7


class CopulaMarginalEntries(NamedTuple):
    """One draw of copula_marginal_entries(): a dataset and an entry per column.

    Attributes:
        dataset: The CopulaDataset, at the smaller row count of
            COPULA_SAMPLE_SIZES and the fixed mix of boundedness. A heavy-tailed
            column's data, boundedness and bounds are replaced: its values come
            from heavy_tailed_values() and its marginal is unbounded, and the
            dataset's correlation no longer describes that column.
        entries: Each column's marginal entry: a MetalogParameters, an
            SPTMetalogParameters or a fitted Metalog.
        kinds: Each column's kind, from MARGINAL_ENTRY_KINDS or
            HEAVY_TAILED_ENTRY_KIND.
        heavy_tailed: For a draw with a heavy-tailed column, its (column,
            family, seed, shape), as heavy_tailed_values() takes them; else None.
    """

    dataset: CopulaDataset
    entries: tuple[MetalogParameters | SPTMetalogParameters | Metalog, ...]
    kinds: tuple[str, ...]
    heavy_tailed: tuple[int, str, int, float] | None


@st.composite
def _ordinary_entry(draw, dataset, column):
    """A fit, three-quantile or fitted entry for one column of a CopulaDataset.

    Args:
        draw: Hypothesis's draw function.
        dataset: The CopulaDataset.
        column: The column's position.

    Returns:
        tuple[str, MetalogParameters | SPTMetalogParameters | Metalog]: The
            entry's kind and the entry. A fitted entry is fitted to the column
            itself, with fit_certified, so the column lies inside its support.
    """
    kind = draw(st.sampled_from(MARGINAL_ENTRY_KINDS))
    boundedness = dataset.boundedness[column]
    lower, upper = dataset.lower_bounds[column], dataset.upper_bounds[column]
    if kind == "three_quantile":
        params = SPTMetalogParameters(
            boundedness=boundedness,
            alpha=draw(alphas()),
            lower_bound=lower,
            upper_bound=upper,
        )
        return kind, params
    params = MetalogParameters(
        boundedness=boundedness,
        method=draw(st.sampled_from(FIT_METHODS)),
        lower_bound=lower,
        upper_bound=upper,
        num_terms=MARGINAL_ENTRY_TERMS,
        term_order=dataset.term_order,
    )
    if kind == "fit":
        return kind, params
    values = MetalogInputData.from_values(
        jnp.asarray(dataset.data[:, column]), DEFAULT_Y, precomputed_quantiles=False
    )
    return kind, fit_certified(values, params)


@st.composite
def _heavy_tailed_column(draw, dataset, column):
    """Put heavy-tailed data and OLS or Lasso fit settings in one column.

    Args:
        draw: Hypothesis's draw function.
        dataset: The CopulaDataset.
        column: The column to replace.

    Returns:
        tuple[CopulaDataset, MetalogParameters, tuple[int, str, int, float]]:
            The dataset with the column's data replaced and its marginal
            unbounded, the column's entry, and its (column, family, seed,
            shape).
    """
    family = draw(st.sampled_from(HEAVY_TAILED_FAMILIES))
    shape = draw(st.floats(0, 1))
    seed = draw(st.integers(0, MAX_HEAVY_TAILED_SEED))
    data = dataset.data.copy()
    data[:, column] = heavy_tailed_values(family, seed, shape, size=data.shape[0])
    unbounded = MetalogBoundedness.UNBOUNDED
    dataset = dataset._replace(
        data=data,
        boundedness=tuple(
            unbounded if j == column else b for j, b in enumerate(dataset.boundedness)
        ),
        lower_bounds=tuple(
            0.0 if j == column else b for j, b in enumerate(dataset.lower_bounds)
        ),
        upper_bounds=tuple(
            0.0 if j == column else b for j, b in enumerate(dataset.upper_bounds)
        ),
    )
    params = MetalogParameters(
        boundedness=unbounded,
        method=draw(st.sampled_from(HEAVY_TAILED_METHODS)),
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=draw(st.sampled_from(HEAVY_TAILED_TERMS)),
        term_order=dataset.term_order,
    )
    return dataset, params, (column, family, seed, shape)


@st.composite
def copula_marginal_entries(draw, dim=None, dependence=None):
    """A joint-model dataset with an entry of a drawn kind for each column.

    The dataset comes from copula_datasets() at the smaller row count of
    COPULA_SAMPLE_SIZES, with the first dim types of BOUNDEDNESS, so the
    columns' static fields come from one fixed mix. Each column's entry is fit
    settings, three-quantile settings or a metalog already fitted to it (see
    _ordinary_entry). In about half the draws one column, at a drawn position,
    instead holds heavy-tailed data with least-squares or Lasso fit settings at
    a term count from HEAVY_TAILED_TERMS, a marginal the certificate may reject.

    Args:
        draw: Hypothesis's draw function.
        dim: Number of variables, or None to draw from COPULA_DIMS.
        dependence: Correlation, or None to draw from DEPENDENCE.

    Returns:
        CopulaMarginalEntries: The dataset, its entries and their kinds.
    """
    if dim is None:
        dim = draw(st.sampled_from(COPULA_DIMS))
    dataset = draw(
        copula_datasets(
            num_rows=min(COPULA_SAMPLE_SIZES),
            dependence=dependence,
            boundedness=BOUNDEDNESS[:dim],
        )
    )
    heavy_tailed = None
    heavy_column = draw(st.integers(0, dim - 1)) if draw(st.booleans()) else None
    if heavy_column is not None:
        dataset, heavy_entry, heavy_tailed = draw(
            _heavy_tailed_column(dataset, heavy_column)
        )
    kinds, entries = [], []
    for column in range(dim):
        if column == heavy_column:
            kind, entry = HEAVY_TAILED_ENTRY_KIND, heavy_entry
        else:
            kind, entry = draw(_ordinary_entry(dataset, column))
        kinds.append(kind)
        entries.append(entry)
    return CopulaMarginalEntries(
        dataset=dataset,
        entries=tuple(entries),
        kinds=tuple(kinds),
        heavy_tailed=heavy_tailed,
    )


# Saved-file mutations (data-model.md, Generated input families, "Saved-file
# mutations"; research.md R13): a valid saved file changed by one operation of
# FR-041. The files are one saved model per loader, and for the joint-model and
# scenario loaders one per family: tests/unit/base/saved_metalogs.py and
# tests/unit/copula/saved_models.py fit them once per process. The mutations
# test the file's structure, not the model in it, so they don't vary term order
# or boundedness (FR-047a).
SAVED_FILE_LOADERS = dict(saved_metalogs.METALOG_LOADERS) | {
    f"{kind}_{family.name.lower()}": loader
    for kind, loader in saved_models.LOADERS.items()
    for family in saved_models.FAMILIES
}
_SAVED_FILE_TEXTS = {
    name: functools.partial(saved_metalogs.saved_text, name)
    for name in saved_metalogs.METALOG_LOADERS
} | {
    f"{kind}_{family.name.lower()}": functools.partial(
        saved_models.saved_text, family, kind
    )
    for kind in saved_models.LOADERS
    for family in saved_models.FAMILIES
}
MUTATION_OPERATIONS = (
    "delete",
    "add_key",
    "repeat_key",
    "replace",
    "lengthen",
    "shorten",
    "change_count",
    "truncate",
)
# Values of another kind (FR-041): null, a string, a boolean, a nested list, an
# object, the non-finite numbers, a very large integer and a negative number. A
# whole number is also replaced by the decimal equal to it.
OTHER_KIND_VALUES = (
    None,
    "text",
    True,
    False,
    [[0.5]],
    {"unknown": 1},
    math.nan,
    math.inf,
    -math.inf,
    10**30,
    -1,
)
# Counts a whole number is changed to, besides one less and one more: the edges
# of the 2-to-30 term limit, and the counts that hung or ended the process
# before the limit existed
COUNT_VALUES = (-1, 0, 1, 2, 30, 31, 2000, 4000, 10**30)
UNKNOWN_FIELD = "unknown_field"
UNKNOWN_FIELD_VALUES = (0, None, "text")
# A key no saved file holds; a repeated field is written in its place, since a
# parsed document can't hold one key twice
_REPEAT_MARKER = "repeated field marker"


@functools.cache
def saved_file_text(name):
    """The valid saved file a mutation starts from.

    Args:
        name: A key of SAVED_FILE_LOADERS.

    Returns:
        str: The text the model's ``dumps`` wrote.
    """
    return _SAVED_FILE_TEXTS[name]()


def _is_whole(value):
    """Whether a parsed JSON value is an integer; true and false aren't."""
    return isinstance(value, int) and not isinstance(value, bool)


def _child_keys(node):
    """The keys of a parsed object, the indices of a list, or none."""
    if isinstance(node, dict):
        return list(node)
    if isinstance(node, list):
        return list(range(len(node)))
    return []


def _node_at(document, path):
    """The value a path of keys and indices leads to in a parsed document."""
    for key in path:
        document = document[key]
    return document


# Where each operation can apply, given the value and the object or list that
# holds it (None for the whole document). Truncation applies to the text.
_ELIGIBLE = {
    "delete": lambda node, parent: parent is not None,
    "add_key": lambda node, parent: isinstance(node, dict),
    "repeat_key": lambda node, parent: isinstance(parent, dict),
    "replace": lambda node, parent: True,
    "lengthen": lambda node, parent: isinstance(node, list) and bool(node),
    "shorten": lambda node, parent: isinstance(node, list) and bool(node),
    "change_count": lambda node, parent: _is_whole(node),
}


def _holds_eligible(node, parent, eligible):
    """Whether the value, or any value inside it, is one eligible applies to."""
    return eligible(node, parent) or any(
        _holds_eligible(node[key], node, eligible) for key in _child_keys(node)
    )


@st.composite
def _mutation_paths(draw, document, eligible):
    """A path to a value an operation applies to, drawn one level at a time.

    At each level the path stops at the value, if the operation applies to it,
    or goes on into one of its children that holds such a value, each choice
    drawn alike. A long list, such as the ranks, counts as one choice per level,
    so the paths don't crowd into it.

    Args:
        draw: Hypothesis's draw function.
        document: The parsed saved file.
        eligible: The operation's test of a value and the value that holds it.

    Returns:
        tuple: The keys and indices from the document to the value.
    """
    path, node, parent = (), document, None
    while True:
        options = [None] if eligible(node, parent) else []
        options += [
            key
            for key in _child_keys(node)
            if _holds_eligible(node[key], node, eligible)
        ]
        key = draw(st.sampled_from(options))
        if key is None:
            return path
        path, node, parent = (*path, key), node[key], node


# The value each operation draws, given the value at the path
_MUTATION_VALUES = {
    "delete": lambda node: st.none(),
    "add_key": lambda node: st.sampled_from(UNKNOWN_FIELD_VALUES),
    "repeat_key": lambda node: st.sampled_from((node, *OTHER_KIND_VALUES)),
    "replace": lambda node: st.sampled_from(
        OTHER_KIND_VALUES + ((float(node),) if _is_whole(node) else ())
    ),
    "lengthen": lambda node: st.none(),
    "shorten": lambda node: st.none(),
    "change_count": lambda node: st.sampled_from((*COUNT_VALUES, node - 1, node + 1)),
}


def _delete(document, path, value):
    """Remove the field or list entry at the path."""
    del value
    del _node_at(document, path[:-1])[path[-1]]
    return document


def _add_unknown_field(document, path, value):
    """Add UNKNOWN_FIELD with the value to the object at the path."""
    _node_at(document, path)[UNKNOWN_FIELD] = copy.deepcopy(value)
    return document


def _replace(document, path, value):
    """Put the value in place of the one at the path, or of the whole document."""
    if not path:
        return copy.deepcopy(value)
    _node_at(document, path[:-1])[path[-1]] = copy.deepcopy(value)
    return document


def _lengthen(document, path, value):
    """Append a copy of the last entry to the list at the path."""
    del value
    entries = _node_at(document, path)
    entries.append(copy.deepcopy(entries[-1]))
    return document


def _shorten(document, path, value):
    """Remove the last entry of the list at the path."""
    del value
    _node_at(document, path).pop()
    return document


_APPLY = {
    "delete": _delete,
    "add_key": _add_unknown_field,
    "replace": _replace,
    "change_count": _replace,
    "lengthen": _lengthen,
    "shorten": _shorten,
}


class SavedFileMutation(NamedTuple):
    """One draw of saved_file_mutations(): a saved file and one change to it.

    Attributes:
        name: The saved file, a key of SAVED_FILE_LOADERS.
        operation: One of MUTATION_OPERATIONS.
        path: The keys and indices from the parsed file to the value changed:
            the field or entry deleted, repeated, replaced or changed; the
            object given an unknown field; the list lengthened or shortened.
            Empty for the whole document, and for a truncation.
        value: The replacement, the changed count, the unknown field's value or
            the repeated field's value; for a truncation, the number of
            characters kept; None for the other operations.
    """

    name: str
    operation: str
    path: tuple
    value: object

    def apply(self, text):
        """The text changed by this mutation.

        Args:
            text: The saved file's text, saved_file_text(self.name).

        Returns:
            str: The mutated text. A repeated field is written into the text
                itself, and NaN and the infinities as JSON's extended tokens.
        """
        if self.operation == "truncate":
            return text[: self.value]
        document = json.loads(text)
        if self.operation == "repeat_key":
            parent = _node_at(document, self.path[:-1])
            parent[_REPEAT_MARKER] = copy.deepcopy(self.value)
            return json.dumps(document).replace(
                json.dumps(_REPEAT_MARKER), json.dumps(self.path[-1]), 1
            )
        mutated = _APPLY[self.operation](document, self.path, self.value)
        return json.dumps(mutated)


@st.composite
def saved_file_mutations(draw, names=None):
    """A valid saved file and one mutation of FR-041 (FR-047).

    Draws the file from names, then the operation from MUTATION_OPERATIONS,
    then, for every operation but truncation, a path to a value it applies to
    (see _mutation_paths) and the value it puts there; a truncation draws the
    number of characters it keeps, fewer than the text has.

    Args:
        draw: Hypothesis's draw function.
        names: The saved files to draw from, keys of SAVED_FILE_LOADERS; None
            for all of them.

    Returns:
        SavedFileMutation: The mutation, which apply() makes to the file's text.
    """
    name = draw(st.sampled_from(tuple(names or SAVED_FILE_LOADERS)))
    operation = draw(st.sampled_from(MUTATION_OPERATIONS))
    text = saved_file_text(name)
    if operation == "truncate":
        kept = draw(st.integers(0, len(text) - 1))
        return SavedFileMutation(name, operation, (), kept)
    document = json.loads(text)
    path = draw(_mutation_paths(document, _ELIGIBLE[operation]))
    value = draw(_MUTATION_VALUES[operation](_node_at(document, path)))
    return SavedFileMutation(name, operation, path, value)


# The benchmark harness's download names (P-X11). A name is one to four parts
# joined by "/", each part a fixed one (a plain name, ".", "..", a hidden name, a
# subfolder, the empty part, or DOWNLOAD_LINK_NAME) or a short text that may hold
# a dot, a backslash, a tilde, a space or a NUL. At most four parent steps, so a
# test whose results folder is five folders inside its own temporary folder keeps
# even a wrongly accepted name inside that folder. An absolute name starts with
# DOWNLOAD_MISSING_ROOT, a folder that doesn't exist, so that writing to it fails
# rather than reaching a real file.
DOWNLOAD_LINK_NAME = "link"
DOWNLOAD_MISSING_ROOT = "/metalog-jax-no-such-folder"
DOWNLOAD_NAME_PARTS = (
    "results.jsonl",
    "manifest.json",
    ".",
    "..",
    ".hidden",
    "sub",
    "",
    DOWNLOAD_LINK_NAME,
)
DOWNLOAD_NAME_ALPHABET = "abz019._-~ \\\x00"
DOWNLOAD_NAME_MAX_PARTS = 4
DOWNLOAD_PART_MAX_SIZE = 8


@st.composite
def download_names(draw):
    """File names a pod's status.json could list, plain or not.

    Returns:
        A strategy of names: a plain file name, or one that is absolute, holds a
        separator or a parent step, is "." or "..", or starts with a dot.
    """
    part = st.one_of(
        st.sampled_from(DOWNLOAD_NAME_PARTS),
        st.text(DOWNLOAD_NAME_ALPHABET, min_size=1, max_size=DOWNLOAD_PART_MAX_SIZE),
    )
    parts = draw(st.lists(part, min_size=1, max_size=DOWNLOAD_NAME_MAX_PARTS))
    name = "/".join(parts)
    if draw(st.booleans()):
        return f"{DOWNLOAD_MISSING_ROOT}/{name}"
    return name


class HomeText(NamedTuple):
    """One draw of home_directory_texts(): text with paths in and near a home.

    Attributes:
        home: The home directory, made up: /home/<user> or /Users/<user>.
        text: Paths and words joined by delimiters. Some paths are in the home
            directory; others only resemble it, with a longer user name or under
            another root.
        redacted: The text with each path in the home directory starting ``~``
            and every other part unchanged.
    """

    home: str
    text: str
    redacted: str


# Text around the home directory (P-X12). A path follows a prefix: none, a
# compiler flag or file://. The home directory's parent folders, and the other
# roots a look-alike path sits under, which never equal the home directory.
HOME_PARENTS = ("/home", "/Users")
HOME_USER_ALPHABET = "abcdefgh"
HOME_USER_MAX_SIZE = 8
HOME_PATH_PREFIXES = ("", "-I", "-L", "file://")
HOME_PATH_TAILS = ("", "/x", "/a/b.txt", "/")
HOME_LOOK_ALIKE_SUFFIXES = ("s", "2", "_old", ".bak")
HOME_OTHER_ROOTS = ("/data", "/mnt/backup", "/srv")
# The delimiters a path may follow and be followed by
HOME_DELIMITERS = (" ", "\t", "\n", ",", ";", ":", "=", "'", '"', "(", ")")
HOME_BRACKETS = ("[", "]", "{", "}")
HOME_WORD_ALPHABET = "abcxyz-_."
HOME_WORD_MAX_SIZE = 6
HOME_TEXT_MAX_PARTS = 6


@st.composite
def _home_text_part(draw, home):
    """One part of a home_directory_texts() text and its redacted form.

    Args:
        draw: Hypothesis's draw function.
        home: The home directory.

    Returns:
        tuple[str, str]: The part, and the part as home_as_tilde must write it.
    """
    kind = draw(st.sampled_from(("home", "longer", "other_root", "word")))
    if kind == "word":
        word = draw(st.text(HOME_WORD_ALPHABET, max_size=HOME_WORD_MAX_SIZE))
        return word, word
    prefix = draw(st.sampled_from(HOME_PATH_PREFIXES))
    tail = draw(st.sampled_from(HOME_PATH_TAILS))
    if kind == "home":
        return prefix + home + tail, prefix + "~" + tail
    if kind == "longer":
        look_alike = home + draw(st.sampled_from(HOME_LOOK_ALIKE_SUFFIXES))
    else:
        look_alike = draw(st.sampled_from(HOME_OTHER_ROOTS)) + home
    return prefix + look_alike + tail, prefix + look_alike + tail


@st.composite
def home_directory_texts(draw):
    """Text with paths in a made-up home directory and paths that resemble it.

    Returns:
        A strategy of HomeText.
    """
    user = draw(st.text(HOME_USER_ALPHABET, min_size=1, max_size=HOME_USER_MAX_SIZE))
    home = f"{draw(st.sampled_from(HOME_PARENTS))}/{user}"
    parts = draw(
        st.lists(_home_text_part(home), min_size=1, max_size=HOME_TEXT_MAX_PARTS)
    )
    delimiters = st.sampled_from(HOME_DELIMITERS + HOME_BRACKETS)
    text, redacted = "", ""
    for raw, expected in parts:
        delimiter = draw(delimiters)
        text, redacted = text + raw + delimiter, redacted + expected + delimiter
    return HomeText(home=home, text=text, redacted=redacted)


# Bimodal 5-term metalogs (Baucells et al. 2025, Section 4.3 and Proposition 8).
# With 5 terms both term orders give the same basis, so the default order is used.
BIMODAL_NUM_TERMS = 5
# |a5| / a2 is drawn with each decade as often from this range. M'' has three roots
# in (0, 1) only when |a5| > 3 sqrt(3) a2, about 5.2 a2: the slope of
# (y (1 - y))^2 is at most 1 / (6 sqrt(3)) in size.
BIMODAL_CURVATURE_RATIOS = (6.0, 1000.0)
# s(1) / a2 is this fraction of a2 / (2 |a5|), about the size below which M'' has
# three roots: never so small that the tail at 1 is an edge zero to rounding, nor
# so close to the limit that the anti-mode and the second mode merge
BIMODAL_TAIL_FRACTIONS = (0.05, 0.95)
# A drawn metalog sits this fraction of the way from its feasible starting point
# to the feasible boundary along its direction (research.md R10): from halfway to
# just inside the boundary, where the density's peaks are sharpest
BIMODAL_BOUNDARY_FRACTIONS = (0.5, 0.999)
# Roots of M'' closer than this in probability are not taken as distinct, so a
# drawn metalog never rests on np.roots separating a near-double root
BIMODAL_ROOT_SEPARATION = 1e-6


def five_term_inflections(a):
    """The roots of M'' of a 5-term metalog in (0, 1), and which of them are modes.

    y^2 (1 - y)^2 M''(y) = 2 a5 (y (1 - y))^2 + a2 (2 y - 1) + a3 / 2 (Baucells et
    al. 2025, proof of Proposition 8). With v = y - 1/2, so y (1 - y) = 1/4 - v^2,
    it is the quartic 2 a5 v^4 - a5 v^2 + 2 a2 v + a5 / 8 + a3 / 2. A root where the
    quartic rises is a mode: M' has a minimum there, so the density a maximum.
    Written in NumPy apart from the library's root cascade.

    Args:
        a: The 5 coefficients, a5 nonzero.

    Returns:
        tuple: The roots as probabilities, increasing, and a boolean array that is
            true where the root is a mode.
    """
    _, a2, a3, _, a5 = np.asarray(a, dtype=np.float64)
    quartic = np.polynomial.Polynomial([a5 / 8 + a3 / 2, 2 * a2, -a5, 0.0, 2 * a5])
    roots = quartic.roots()
    v = np.sort(roots[roots.imag == 0].real)
    v = v[np.abs(v) < 0.5]
    return v + 0.5, quartic.deriv()(v) > 0


def five_term_slope(a, y):
    """M'(y) of a 5-term metalog, from its derivative term by term, in NumPy.

    Args:
        a: The 5 coefficients.
        y: Probabilities in (0, 1).

    Returns:
        M' at each probability.
    """
    _, a2, a3, a4, a5 = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    v, w = y - 0.5, y * (1 - y)
    return a2 / w + a3 * (np.log(y / (1 - y)) + v / w) + a4 + 2 * a5 * v


@st.composite
def bimodal_five_term_metalogs(draw):
    """Unbounded 5-term metalogs whose density has two modes.

    The start is the uniform metalog a = (a1, 0, 0, 1, 0), which is feasible. The
    direction is d = (0, 1, a3, 0, |a5| / a2) with the ratio from
    BIMODAL_CURVATURE_RATIOS, and with the tail at probability 1 almost closed: s(1) = 1
    + a3 / 2 is a drawn fraction of a2^2 / (2 |a5|), about the size below which M'' has
    three roots, from BIMODAL_TAIL_FRACTIONS. Along a + t d, M' at the modes of d falls
    in proportion to t, while M'' keeps the roots of d, so the feasible boundary is at t
    = -1 / min M'_d over the modes of d. The drawn metalog sits at a fraction of that
    distance from BIMODAL_BOUNDARY_FRACTIONS, is scaled by a size from A2_SIZE_RANGE,
    and in half the draws is mirrored, which puts the second mode near probability 0
    instead of 1. A draw is kept when M'' has two modes, from the closed form of
    five_term_inflections.

    Args:
        draw: Hypothesis's draw function.

    Returns:
        A Metalog with BIMODAL_NUM_TERMS terms, unbounded.
    """
    exponents = np.log10(BIMODAL_CURVATURE_RATIOS)
    ratio = 10 ** draw(st.floats(*exponents))
    near_tail = draw(st.floats(*BIMODAL_TAIL_FRACTIONS)) / (2 * ratio)
    direction = np.array([0.0, 1.0, 2 * (near_tail - 1), 0.0, ratio])
    roots, is_mode = five_term_inflections(direction)
    assume(np.count_nonzero(is_mode) == 2)
    assume(np.min(np.diff(roots)) > BIMODAL_ROOT_SEPARATION)
    least_slope = float(np.min(five_term_slope(direction, roots[is_mode])))
    assume(least_slope < 0)  # else every point of the ray is feasible
    distance = draw(st.floats(*BIMODAL_BOUNDARY_FRACTIONS)) / -least_slope
    start = np.array([draw(st.floats(*A1_RANGE)), 0.0, 0.0, 1.0, 0.0])
    a = draw(st.floats(*A2_SIZE_RANGE)) * (start + distance * direction)
    if draw(st.booleans()):
        a = mirror_coefficients(a)
    params = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.OLS,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=BIMODAL_NUM_TERMS,
    )
    return Metalog(params, jnp.asarray(a, dtype=jnp.float64))


# 3-term Feasible fits whose OLS fit is infeasible (Baucells et al. 2025,
# Proposition 7). The 3-term OLS fit of a lognormal sample has a3 > THETA_3 a2 in
# 197 of 200 samples at sigma = 1.25 and in every one from 1.5 up. At 2.5 the
# sample's spread is still under 41 times the best feasible a2, so the Feasible
# solver's margin, 1e-6 of the spread, moves its fit by about 4e-5 of a2.
SKEWED_SAMPLE_SIGMAS = (1.25, 2.5)


@st.composite
def skewed_three_term_fit_inputs(draw):
    """Unbounded 3-term Feasible fit inputs whose OLS fit is nearly always infeasible.

    A seeded lognormal sample with sigma from SKEWED_SAMPLE_SIGMAS, mirrored in half
    the draws so that the OLS fit leaves the feasible set on either side (a3 above
    THETA_3 a2, or below its negative). It is then scaled by a size from
    A2_SIZE_RANGE and shifted by a value from A1_RANGE, which scales every
    coefficient of a fit and shifts a1.

    Args:
        draw: Hypothesis's draw function.

    Returns:
        tuple: The input data, at the default probabilities, and the parameters.
    """
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    x = rng.lognormal(sigma=draw(st.floats(*SKEWED_SAMPLE_SIGMAS)), size=SAMPLE_SIZE)
    if draw(st.booleans()):
        x = -x
    x = draw(st.floats(*A1_RANGE)) + draw(st.floats(*A2_SIZE_RANGE)) * x
    params = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=3,
    )
    data = MetalogInputData.from_values(
        jnp.asarray(x), DEFAULT_Y, precomputed_quantiles=False
    )
    return data, params


# Grid steps on the standard normal scale that tied_copula_datasets() rounds to.
# Both are coarse: about 4 / step distinct values hold nearly every draw, so each
# column of either row count in COPULA_SAMPLE_SIZES repeats many of its values.
TIE_GRID_STEPS = (0.25, 0.5)


def has_ties_in_every_column(data):
    """Whether every column of the (n, d) data repeats a value."""
    return all(np.unique(column).size < column.size for column in data.T)


@st.composite
def tied_copula_datasets(
    draw, dim=None, num_rows=None, dependence=None, boundedness=None
):
    """Seeded Gaussian copula data rounded to a coarse grid, so every column ties.

    Draws n rows from a Gaussian copula with dependence_correlation(), as
    copula_datasets() does, rounds each standard normal draw to a multiple of a
    step from TIE_GRID_STEPS, and maps each column onto the support of its own
    boundedness by the same strictly increasing transform. Rounding before the
    transform keeps every value inside its support, and the transform keeps the
    ties. Unlike copula_datasets(), the data are not tie-free: the properties
    stated for tied data run on these.

    Args:
        draw: Hypothesis's draw function.
        dim: Number of variables, or None to draw from COPULA_DIMS; ignored when
            boundedness is given.
        num_rows: Number of rows, or None to draw from COPULA_SAMPLE_SIZES.
        dependence: Correlation, or None to draw from DEPENDENCE.
        boundedness: Each column's MetalogBoundedness, or None to draw each from
            BOUNDEDNESS. A fixed mix keeps the marginals' static fields fixed.

    Returns:
        A CopulaDataset whose data repeat values in every column.
    """
    if boundedness is not None:
        dim = len(boundedness)
    elif dim is None:
        dim = draw(st.sampled_from(COPULA_DIMS))
    if num_rows is None:
        num_rows = draw(st.sampled_from(COPULA_SAMPLE_SIZES))
    if dependence is None:
        dependence = draw(st.sampled_from(DEPENDENCE))
    if boundedness is None:
        boundedness = tuple(draw(st.sampled_from(BOUNDEDNESS)) for _ in range(dim))
    step = draw(st.sampled_from(TIE_GRID_STEPS))
    correlation = dependence_correlation(dim, dependence)
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    z = rng.multivariate_normal(np.zeros(dim), correlation, size=num_rows)
    z = step * np.round(z / step)
    data = np.column_stack([to_support(z[:, j], b) for j, b in enumerate(boundedness)])
    assume(has_ties_in_every_column(data))
    return CopulaDataset(
        data=data,
        boundedness=boundedness,
        lower_bounds=tuple(SUPPORT_BOUNDS[b][0] for b in boundedness),
        upper_bounds=tuple(SUPPORT_BOUNDS[b][1] for b in boundedness),
        term_order=draw(st.sampled_from(TERM_ORDERS)),
        variable_ids=draw(copula_variable_ids(dim)),
        correlation=correlation,
    )


# The marginal mixes the joint-model and scenario properties fit: one model of
# each dimension in COPULA_DIMS, all four boundedness types at dimension 4 and
# the two half-bounded ones at dimension 2. A model compiles once per mix of its
# marginals' static fields, and each mix is compiled for both families and both
# term orders, so one mix per dimension covers every type while bounding
# compilation.
COPULA_BOUNDEDNESS_MIXES = (
    (MetalogBoundedness.STRICTLY_LOWER_BOUND, MetalogBoundedness.STRICTLY_UPPER_BOUND),
    BOUNDEDNESS,
)


def copula_mix_datasets(num_rows=None, dims=COPULA_DIMS, *, tied=False):
    """Copula datasets whose columns follow a mix from COPULA_BOUNDEDNESS_MIXES.

    Args:
        num_rows: Number of rows, or None to draw from COPULA_SAMPLE_SIZES.
        dims: The dimensions to draw, each in COPULA_DIMS.
        tied: Whether to draw tied_copula_datasets() instead of the tie-free
            copula_datasets().

    Returns:
        A strategy of CopulaDataset, shrinking towards the first mix.
    """
    datasets = tied_copula_datasets if tied else copula_datasets
    mixes = [mix for mix in COPULA_BOUNDEDNESS_MIXES if len(mix) in dims]
    return st.sampled_from(mixes).flatmap(
        lambda mix: datasets(num_rows=num_rows, boundedness=mix)
    )


def fit_copula_submodel(model, data, columns):
    """Fit model's family to some columns of its data, with model's marginals.

    The submodel's ranks, or its Kendall's tau-b correlations, are those of the
    same columns, so it is the margin of model on them. A Student-t submodel
    keeps model's degrees of freedom, because a profile likelihood over fewer
    columns may choose another.

    Args:
        model: A fitted copula of data.
        data: The (n, d) data model was fitted to.
        columns: The positions of the columns to keep, at least two.

    Returns:
        MetalogCopula: The fitted submodel, its columns in the given order.
    """
    columns = list(columns)
    options = {}
    if model.family == CopulaFamily.STUDENT_T:
        options["df"] = float(model.df)
    return fit_copula(
        jnp.asarray(data[:, columns]),
        [model.marginals[j] for j in columns],
        np.asarray(model.variable_ids)[columns].tolist(),
        family=model.family,
        **options,
    )


def fit_certified_in_order(data, params):
    """Fit as fit_certified() does, reading the coefficients in their term order.

    An OLS or Lasso fit that raises, or returns a model the certificate rejects
    in params.term_order, is refitted by Feasible. Whether or not the fit itself
    certifies, the model returned is one the certificate accepts.

    Args:
        data: The fit's MetalogInputData.
        params: The fit's MetalogParameters.

    Returns:
        Metalog: The fitted model.
    """
    if params.method != MetalogFitMethod.Feasible:
        try:
            m = fit(data, params)
        except checkify.JaxRuntimeError:
            m = None
        if m is not None and is_certified(m.a, params.term_order):
            return m
        params = params.replace(method=MetalogFitMethod.Feasible)
    return fit(data, params)


@st.composite
def ordered_fitted_metalogs(draw, boundedness=None, term_counts=NUM_TERMS):
    """A fitted Metalog of a drawn boundedness, fit method and term order.

    Draws its data and settings as fit_inputs() does, and its term order from
    TERM_ORDERS, which give different functions from 7 terms on.

    Args:
        draw: Hypothesis's draw function.
        boundedness: The MetalogBoundedness, or None to draw it from BOUNDEDNESS.
        term_counts: The term counts to draw from.

    Returns:
        Metalog: The model fit_certified_in_order() fits.
    """
    data, params = draw(fit_inputs(boundedness, term_counts=term_counts))
    params = params.replace(term_order=draw(st.sampled_from(TERM_ORDERS)))
    return fit_certified_in_order(data, params)
