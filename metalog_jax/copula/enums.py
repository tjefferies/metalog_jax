# Copyright: Travis Jefferies 2026
"""Enumeration types for the metalog copulas.

The public enums choose a copula family, its dependence estimator, how its
degrees of freedom are chosen and how each variable is conditioned. They are
saved by integer value, so a member's value never changes. Two more public
enums choose what a copula plot shows and on which scale. They aren't saved,
but the single-variable plot types keep the integer values of
``MetalogPlotOptions``.

The private tuning Enums hold every numerical setting of the copula code: block
sizes, iteration counts, grids, floors and clamps. Each is ``@unique``, so two
members with equal values can't become aliases of each other, and is read
through ``.value``. Their values may change between releases, because saved
files don't depend on them, except for the two floors in ``_Floors`` and the
largest stream ID in ``_StreamIds``, which load checks saved files against.

The plot settings are split over six tuning Enums, one per concern
(``_PlotPairGrid``, ``_PlotScenarios``, ``_PlotResolution``, ``_PlotSampling``,
``_PlotCurve`` and ``_PlotKernel``), because three of them are 8 and a
``@unique`` Enum can't hold two equal values.

Classes:
    CopulaFamily: Copula families (EMPIRICAL_BETA, STUDENT_T).
    DependenceEstimator: Dependence estimators (EMPIRICAL_RANKS, KENDALL_TAU_B).
    DegreesOfFreedomMethod: Student-t degrees of freedom (FIXED, PROFILE_LIKELIHOOD).
    ConditionMode: How a variable is conditioned (FREE, EQUAL, INTERVAL).
    CopulaPlotOptions: Copula plot types (PDF, CDF, SF, SAMPLES, DEPENDENCE).
    CopulaPlotScale: The scale a copula plot is drawn on (DATA, COPULA).

Example:
    >>> from metalog_jax.copula.enums import CopulaFamily
    >>> CopulaFamily.STUDENT_T.value
    1
    >>> CopulaFamily.from_value(0)
    <CopulaFamily.EMPIRICAL_BETA: 0>

See Also:
    metalog_jax.base.enums: CustomIntEnum, the base of the public enums.
    metalog_jax.base.enums: MetalogPlotOptions, a single metalog's plot types.
    metalog_jax.copula: The copula package these enums configure.

References:
    Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta copula.
    Journal of Multivariate Analysis, 155, 35-51.
    https://doi.org/10.1016/j.jmva.2016.11.010
    Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
    International Statistical Review, 73(1), 111-129.
    https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
    Higham, N. J. (2002). Computing the nearest correlation matrix: a problem
    from finance. IMA Journal of Numerical Analysis, 22(3), 329-343.
    https://doi.org/10.1093/imanum/22.3.329
    Genz, A., & Bretz, F. (2002). Comparison of methods for the computation of
    multivariate t probabilities. Journal of Computational and Graphical
    Statistics, 11(4), 950-971. https://doi.org/10.1198/106186002394
"""

import math
from enum import Enum, unique

from metalog_jax.base.enums import CustomIntEnum


@unique
class CopulaFamily(CustomIntEnum):
    """Enumeration of copula families.

    Saved by integer value, so a member's value never changes.

    Attributes:
        EMPIRICAL_BETA: The empirical beta copula (Segers, Sibuya & Tsukahara
            2017): non-parametric, a smooth version of the empirical copula
            built from the data's average ranks.
        STUDENT_T: The Student-t copula (Demarta & McNeil 2005): a correlation
            matrix and degrees of freedom.

    Example:
        >>> CopulaFamily.STUDENT_T.value
        1
    """

    EMPIRICAL_BETA = 0
    STUDENT_T = 1


@unique
class DependenceEstimator(CustomIntEnum):
    """Enumeration of the ways a copula's dependence is estimated.

    Each family has a fixed default and accepts only its own estimator. Saved by
    integer value, so a member's value never changes.

    Attributes:
        EMPIRICAL_RANKS: The data's average ranks, kept as they are. The
            empirical beta copula's estimator.
        KENDALL_TAU_B: The exact Kendall tau-b of each pair, inverted to a
            correlation by rho = sin(pi tau / 2). The Student-t copula's
            estimator.

    Example:
        >>> DependenceEstimator.KENDALL_TAU_B.value
        1
    """

    EMPIRICAL_RANKS = 0
    KENDALL_TAU_B = 1


@unique
class DegreesOfFreedomMethod(CustomIntEnum):
    """Enumeration of the ways a Student-t copula's degrees of freedom are chosen.

    Saved by integer value, so a member's value never changes.

    Attributes:
        FIXED: The degrees of freedom the user gave.
        PROFILE_LIKELIHOOD: The value on the grid ``_DfGrid.VALUES`` that
            maximizes the profile likelihood of the pseudo-observations.

    Example:
        >>> DegreesOfFreedomMethod.PROFILE_LIKELIHOOD.value
        1
    """

    FIXED = 0
    PROFILE_LIKELIHOOD = 1


@unique
class ConditionMode(CustomIntEnum):
    """Enumeration of the ways a variable is conditioned.

    Saved by integer value, so a member's value never changes.

    Attributes:
        FREE: The variable is not conditioned.
        EQUAL: The variable equals a given value.
        INTERVAL: The variable lies in a given interval, whose ends may be
            infinite.

    Example:
        >>> ConditionMode.INTERVAL.value
        2
    """

    FREE = 0
    EQUAL = 1
    INTERVAL = 2


@unique
class CopulaPlotOptions(CustomIntEnum):
    """Enumeration of the plot types of a copula with metalog marginals.

    PDF, CDF and SF have the names and integer values of
    ``MetalogPlotOptions.PDF``, ``.CDF`` and ``.SF``, so a single metalog's
    plot type is converted to a copula's by its integer value. Their values
    are written out here, not generated, so a change in either enum is seen.

    Attributes:
        PDF: The density view: each pair of variables as the probability of
            each grid cell, and each variable's own density curve.
        CDF: The cumulative view: each pair's joint cumulative probability,
            and each variable's own cumulative curve.
        SF: The survival view: each pair's joint exceedance probability, and
            each variable's own survival curve.
        SAMPLES: The samples view: a scatter of the model's samples for each
            pair, and a histogram of each variable's.
        DEPENDENCE: The dependence view: the strength of dependence between
            every pair of variables, for any number of variables.

    Example:
        >>> CopulaPlotOptions.SAMPLES.value
        4
        >>> from metalog_jax.base.enums import MetalogPlotOptions
        >>> CopulaPlotOptions.from_value(int(MetalogPlotOptions.CDF))
        <CopulaPlotOptions.CDF: 2>
    """

    PDF = 1
    CDF = 2
    SF = 3
    SAMPLES = 4
    DEPENDENCE = 5


@unique
class CopulaPlotScale(CustomIntEnum):
    """Enumeration of the scales a copula plot is drawn on.

    Attributes:
        DATA: The variables' own scales: each axis runs over its variable's
            values, through that variable's metalog marginal.
        COPULA: The copula scale: each axis runs over probabilities in (0, 1),
            so the plot shows the dependence alone, without the marginals.

    Example:
        >>> CopulaPlotScale.COPULA.value
        1
    """

    DATA = 0
    COPULA = 1


@unique
class _RankPadding(Enum):
    """Row padding of the empirical beta copula's ranks.

    The ranks are padded, with a boolean mask, to the next power of two at or
    above max(n, MIN_ROWS) rows, so that datasets of nearby sizes share one
    compiled shape. Saved files store the ranks without padding, which is
    rebuilt from this Enum on load.

    Attributes:
        MIN_ROWS: The fewest rows a padded rank matrix has.
    """

    MIN_ROWS = 64


@unique
class _Blocks(Enum):
    """Block sizes that bound the memory of the copula's batched loops.

    Work runs through fixed-size tiles, so a point evaluated alone gives the
    same result as the same point inside a batch. Query and row tiles aren't
    padded: when the tile size doesn't divide the work, the last tile ends at
    the last item, overlapping the one before, and only queries fewer than one
    tile are padded to one tile by repeating the last. Tau pairs and special
    function points are padded to a whole tile.

    Attributes:
        QUERY: Query points per tile of every evaluator and its marginal
            conversions.
        ROW: Rank rows per tile of the empirical beta density and CDF. An
            online logsumexp across row tiles keeps the density's memory at
            O(QUERY x ROW); the CDF's row loop gathers each tile's factors
            from the rank-lattice windows and adds their products to a
            running sum.
        CDF_QUERY: Query points per tile of the empirical beta CDFs and of
            both families' conditional CDFs and quantiles. The Student-t joint
            and copula CDFs run in tiles of LATTICE_QUERIES.
        TAU_PAIRS: Variable pairs per tile of the Kendall tau-b computation.
        SPECIAL_FUNCTION: Points per tile of the inverse beta and gamma
            functions. Their work is elementwise, but XLA compiles a lone
            scalar differently from an array, and the last bits can differ, so
            a point goes through a tile of this size even when alone.
        LATTICE_POINTS: The most lattice points per block of the multivariate
            t CDF's integration, in the stages a query runs on its own. A
            block is evaluated under every shift at once, each point with its
            antithetic partner, so a query's working memory is a few arrays
            of 2 x ``_MvtCdf.SHIFTS`` x this many points x d float64 values,
            whatever ``_MvtCdf.MAX_POINTS`` is. A block of fewer than about
            32,768 evaluations runs on one thread on a CPU, at about twice
            the cost per evaluation; this size gives 40,960.
        LATTICE_OPENING_POINTS: The most lattice points per block in the
            opening stages, which a tile of ``LATTICE_QUERIES`` queries runs
            together: 81,920 evaluations per block.
        LATTICE_QUERIES: Queries per tile of the multivariate t CDF. A tile's
            opening stages are evaluated for all of its queries at once; its
            later stages one query at a time. Measured on 1,000 queries at
            d = 20 (see ``_MvtCdf``) with opening blocks of 512 points: 10.3 s
            with tiles of 4, 8.1-8.4 s with 8 and 13.9 s with 16. Tiles of 32
            with opening blocks of 128 points took 7.4 s, but a call is padded
            to a whole tile, so one query alone took three times as long.
        MIXTURE_TERMS: The most beta mixture terms per query tile of an
            empirical beta scenario's conditional densities, each variable's
            own: a tile holds this many divided by the rank lattice's 2 n_pad
            points, at most QUERY and at least 1, so each of its float64
            temporaries is about 8 MB whatever n is. Measured at n = 100,000,
            d = 20 and 201 points: 0.8-1.3 s a call with budgets from 262,144
            to 16,777,216 terms, so the size matters little and the smaller
            memory wins.
    """

    QUERY = 256
    ROW = 4096
    CDF_QUERY = 64
    TAU_PAIRS = 32
    SPECIAL_FUNCTION = 128
    LATTICE_POINTS = 2048
    LATTICE_OPENING_POINTS = 512
    LATTICE_QUERIES = 8
    MIXTURE_TERMS = 1_048_576


@unique
class _RankLattice(Enum):
    """Window of the rank lattice that the empirical beta CDF kernels evaluate.

    A beta CDF with a + b = n + 1 is within 1e-30 of 0 or 1 at lattice points
    further than about 6/sqrt(n) from u, so only a window around u is
    evaluated.

    Attributes:
        WINDOW: The window length, in units of the square root of the padded
            row count: WINDOW x sqrt(n_pad) lattice points, capped at the
            lattice.
    """

    WINDOW = 24


@unique
class _InverseBeta(Enum):
    """Iteration counts and switch-over points of the inverse incomplete beta.

    Sized on an Apple M3 laptop (8 cores, 8 GB) against
    ``scipy.special.betaincinv``, and against 40-digit mpmath where scipy was
    in doubt, over a and b in [0.25, 1e5] and over a up to 5e5 with b up to 50,
    for tail probabilities from 1e-300 to 0.45 on both sides. Members need
    distinct values, so no two may be equal.

    Attributes:
        HALLEY_STEPS: The most bracketed Halley steps (in log x) from the
            starting point. A point stops at its first step of at most
            CONVERGED_STEP, and the loop ends once every point of a tile has.
            Every resolvable point converged within 5; 8 leaves a margin.
        BISECTION_FALLBACK: Bisection steps on the bracket Halley's method
            left, for any point it leaves unconverged. On the log scale, 64
            halve a bracket as wide as [1e-308, 1/2] below float64 spacing.
        CONVERGED_STEP: A last Halley step in log x at most this size counts
            as converged; a point with a larger one gets the bisection steps.
        CONTINUED_FRACTION_TERMS: The most terms of the continued fraction
            of the forward function I_x(a, b); a point stops once its terms
            settle, and a tile once all of its points have. It converges most
            slowly near the mean with both shape parameters large: at
            a = b = 1e5, 150 terms leave a relative error near 1e-11 and 250
            reach rounding.
        ASYMPTOTIC_MIN_LARGE_SHAPE: The forward function uses DiDonato &
            Morris's (1992) BGRAT expansion, not the continued fraction, where
            x >= 1/2, one shape parameter is at least this and the other at
            most ASYMPTOTIC_MAX_SMALL_SHAPE. That is where x lies close to 1
            and the continued fraction loses up to ten digits.
        ASYMPTOTIC_MAX_SMALL_SHAPE: The largest small shape parameter BGRAT is
            used for.
        ASYMPTOTIC_TERMS: Terms of the BGRAT expansion.
        ASYMPTOTIC_GAMMA_TERMS: Terms of the series or continued fraction of
            the incomplete gamma function inside BGRAT, whose shape parameter
            is at most ASYMPTOTIC_MAX_SMALL_SHAPE; 40 already reach rounding.
        NORMAL_START_MIN_SHAPE: Where both shape parameters are at least this
            and the normal deviate of the tail probability is at most
            NORMAL_START_MAX_DEVIATE, the solve always starts from the normal
            approximation of Cran, Martin & Thomas (1977). Over a and b in
            [10, 1e5] within 6 deviates it lay within 5% of the root, where
            the power-law start, which the starting point's closer-miss test
            often kept there, was off by a factor of e to e^2.5. At shapes
            between 1 and 3 the normal start can be off by a factor of 3 even
            within 3 deviates.
        NORMAL_START_MAX_DEVIATE: The largest normal deviate, in absolute
            value, the normal start is always used for. Beyond 6 it drifts,
            up to a factor of e^14 at 9 to 40 deviates and shapes of 10 to 30,
            and the closer-miss test picks the start.
    """

    HALLEY_STEPS = 8
    BISECTION_FALLBACK = 64
    CONVERGED_STEP = 1e-12
    CONTINUED_FRACTION_TERMS = 300
    ASYMPTOTIC_MIN_LARGE_SHAPE = 15.0
    ASYMPTOTIC_MAX_SMALL_SHAPE = 1.0
    ASYMPTOTIC_TERMS = 30
    ASYMPTOTIC_GAMMA_TERMS = 80
    NORMAL_START_MIN_SHAPE = 10.0
    NORMAL_START_MAX_DEVIATE = 6.0


@unique
class _InverseT(Enum):
    """Settings of the Student-t quantile's solve from Hill's starting point.

    Hill's (1970) approximation starts close enough to the root that fewer
    bracketed Halley steps than ``_InverseBeta.HALLEY_STEPS`` reach it. Sized
    on the same laptop over the profile likelihood's grid and rank lattice at
    n = 100,000: the first step was at most 6e-5 in log x and the second at
    most 2e-14, below ``_InverseBeta.CONVERGED_STEP``. A point the steps leave
    unconverged still gets ``_InverseBeta.BISECTION_FALLBACK`` bisection steps,
    so the accuracy doesn't depend on the start.

    Attributes:
        HALLEY_STEPS: Bracketed Halley steps from Hill's starting point.
        MIN_HILL_DF: At or below this many degrees of freedom Hill's
            approximation isn't used, and AS 109's starting point is.
    """

    HALLEY_STEPS = 2
    MIN_HILL_DF = 1.0


@unique
class _ContinuedFraction(Enum):
    """When a continued fraction's derivative stops taking terms.

    Attributes:
        TANGENT_SETTLED: A step's change to the tangent of the fraction's log
            counts as 0 at most this share of the two numbers it is the
            difference of, and of the sum so far. It is 16 ulps, above the few
            that difference rounds to.
    """

    TANGENT_SETTLED = 2.0**-48


@unique
class _InverseGamma(Enum):
    """Iteration counts of the inverse regularized lower incomplete gamma function.

    Sized on an Apple M3 laptop (8 cores, 8 GB) against
    ``scipy.special.gammaincinv``, over a in [0.25, 1e5] and p from 1e-300 to
    1 - 1e-16. Members need distinct values, so no two may be equal.

    Attributes:
        HALLEY_STEPS: The most bracketed Halley steps (in log x) from the
            starting point. A point stops at its first step of at most
            CONVERGED_STEP, and the loop ends once every point of a tile has.
            Every point converged within 4; 8 leaves a margin.
        BISECTION_FALLBACK: Bisection steps on the bracket Halley's method
            left, for any point it leaves unconverged.
        CONVERGED_STEP: A last Halley step in log x at most this size counts
            as converged; a point with a larger one gets the bisection steps.
        FORWARD_TERMS: The most terms of the series or continued fraction of
            the forward function P(a, x); a tile of points stops sooner, once
            all of them have settled. Near x = a both need about 9 sqrt(a)
            terms: at a = 1e5, 2000 leave a relative error near 1e-12 and 3000
            reach rounding. Larger a needs more.
    """

    HALLEY_STEPS = 8
    BISECTION_FALLBACK = 64
    CONVERGED_STEP = 1e-12
    FORWARD_TERMS = 3000


@unique
class _StirlingSeries(Enum):
    """Where the special functions switch to the Stirling series for log Gamma.

    Attributes:
        MIN_ARGUMENT: From this argument up, log Gamma(z) minus its leading
            Stirling terms is summed as the Stirling series (to z^-15, an error
            below 2e-18 here); below it, it is taken from lgamma.
    """

    MIN_ARGUMENT = 10.0


@unique
class _ConditionalPpf(Enum):
    """Iteration count of the empirical beta conditional quantile.

    The quantile is solved on the logit scale, inside the bracket the interval
    condition gives.

    Attributes:
        NEWTON_STEPS: Bracketed Newton steps, with a bisection step whenever
            Newton leaves the bracket.
    """

    NEWTON_STEPS = 8


@unique
class _DfGrid(Enum):
    """Grid of Student-t degrees of freedom searched by profile likelihood.

    A fixed grid means one compile, no optimizer to tune, and a deterministic
    result.

    Attributes:
        VALUES: The degrees of freedom tried, from 2 to 100, denser where the
            likelihood changes fastest.
    """

    VALUES = (
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        10.0,
        12.0,
        15.0,
        20.0,
        25.0,
        30.0,
        40.0,
        50.0,
        75.0,
        100.0,
    )


@unique
class _Higham(Enum):
    """Iteration count of the nearest correlation matrix projection.

    Higham's (2002) alternating projections with Dykstra's correction repair a
    Kendall correlation matrix whose smallest eigenvalue is below
    ``_Floors.EIGENVALUE``.

    Attributes:
        ITERATIONS: Alternating projection steps.
    """

    ITERATIONS = 100


@unique
class _Floors(Enum):
    """Floors that are documented behavior, not tuning constants.

    Load checks saved files against both members, so either can only go down:
    raising one could make a file an earlier release saved fail to load, which
    is a breaking change.

    Attributes:
        EIGENVALUE: The smallest eigenvalue a Student-t correlation matrix may
            have, checked when fitting and again when loading. Can only go
            down.
        LOG_INTERVAL_PROBABILITY: The log of the smallest probability, 1e-300,
            that a conditioning interval may have; a smaller one is rejected
            when conditioning and again when loading. Identical to
            ``math.log(1e-300)``. Can only go down.
    """

    EIGENVALUE = 1e-10
    LOG_INTERVAL_PROBABILITY = math.log(1e-300)


@unique
class _Rounding(Enum):
    """How far a user's input may miss an exact property through rounding.

    Attributes:
        CORRELATION: The most any entry of a correlation matrix may move to
            make the matrix exactly symmetric with a unit diagonal. NumPy's
            ``corrcoef`` needs up to 2.2e-16 and ``Z.T @ Z / n`` of
            standardized data about 3e-15; 1e-14 leaves room for both.
    """

    CORRELATION = 1e-14


@unique
class _StreamIds(Enum):
    """The range of a stream ID, documented behavior and not a tuning constant.

    A variable ID or a row stream ID names the uniform stream it draws from,
    and the stream draws, jax.random's and HDR's, are documented for IDs from
    0 to MAX. Fit and load both check every variable ID and row stream ID
    against MAX, so a fit never gives a model whose saved file is refused. MAX
    can only go up: lowering it could make a file an earlier release saved
    fail to load, which is a breaking change.

    Attributes:
        MAX: The largest stream ID, 2**31 - 1, the largest int32. A variable ID
            or ``row_stream_id`` above it is refused by a fit and on load.
    """

    MAX = 2**31 - 1


@unique
class _UniformClamp(Enum):
    """Clamp that keeps uniforms inside the open interval (0, 1).

    Attributes:
        EPS: Uniforms are clamped to [EPS, 1 - EPS] before any quantile
            transform, and copula-scale logits to +-logit(EPS). A conditioned
            scenario widens the logit clamp of an ``INTERVAL`` variable to
            take in its interval, [min(-logit(1 - EPS), lower), max(logit(1 -
            EPS), upper)] capped at +-``_LogitScale.BOUND``, so its samples
            and quantiles stay inside a tail interval. Identical to
            ``2.0**-53``, the float64 spacing just below 1, so 1 - EPS is the
            largest float64 below 1.
    """

    EPS = 2.0**-53


@unique
class _MvtCdf(Enum):
    """Settings of the randomized lattice rule for the multivariate t CDF.

    A rank-1 Richtmyer lattice with antithetic pairs, randomized by SHIFTS
    shifts drawn from the fixed key SHIFT_SEED, so results are deterministic
    (Genz & Bretz 2002). Each query's lattice grows in stages, and a query
    stops once its error estimate, ERROR_MULTIPLIER standard errors across
    the shifts, has been at most ERROR_TARGET at CONFIRMING_STAGES + 1 stages
    in a row, or at MAX_POINTS points.

    Chosen on an Apple M3 laptop (8 cores, 8 GB) on two measures. One is the
    test grid: 52 cases of three queries each at d from 2 to 20, correlations
    of 0.5 and 0.95 in size and 2 to 50 degrees of freedom, where a case passes
    when its error estimates and its errors against scipy are all at most 1e-4.
    The other is the time of 1,000 queries drawn from a multivariate t
    distribution at d = 20 with correlations of 0.5 and 4 degrees of freedom.
    No single lattice size does both: of the sizes tried with 10 shifts, 35
    cases miss at 2,048 points, 11 at 8,192, 5 at 32,768 and none at 65,536,
    where the 1,000 queries take about 420 s. With stages, as set here, all 52
    cases pass, with a largest error estimate of 9.3e-5 and a largest error
    against scipy of 6.9e-5, and the 1,000 queries take 8.1 s.

    Members need distinct values, and an Enum treats 3 and 3.0 as one value:
    ERROR_MULTIPLIER stays a float, and no integer member may be 3. No other
    member may equal SHIFT_SEED's 0 either.

    Attributes:
        FIRST_STAGE_POINTS: Lattice points per shift at the end of the first
            stage.
        STAGE_GROWTH: Where the stages after a power-of-two multiple of
            FIRST_STAGE_POINTS end, as multiples of it: one stage halfway to
            the next doubling and one at it, so stages end at 1, 1.5, 2, 3,
            4, 6, ... times FIRST_STAGE_POINTS. A lattice of any length
            keeps the points of a shorter one, so a stage costs only its new
            points, and the half steps let a query stop sooner than doubling
            alone would.
        MAX_POINTS: The most lattice points per shift. A query that hasn't
            stopped by then returns its estimates at this size, whatever its
            error estimate. No query of the test grid or of the timed sets
            (d = 5, 10 and 20 at correlations of 0.5; d = 20 at 0.95) gets
            this far: the grid passes the same at 65,536, and the doubling
            is a margin for harder queries. The radial factors of a call
            take up to 16 x SHIFTS x this many bytes.
        ERROR_TARGET: The error estimate a query must reach to stop, the
            absolute accuracy the CDF is held to.
        CONFIRMING_STAGES: How many stages before the current one must also
            have had an error estimate within ERROR_TARGET for a query to
            stop; the first CONFIRMING_STAGES + 1 stages are the ones every
            query runs. An estimate from 10 shifts is noisy, and stopping at
            the first small one (0 here) picks out the stages where it
            happens to be low: 6 grid cases then miss, with errors against
            scipy up to 1.3e-4, in 5.3 s for the 1,000 queries. With 1, two
            stages in a row, the grid passes (largest estimate 9.3e-5,
            largest error 6.9e-5) in 8.1 s. With 2 it passes with a slightly
            wider margin (9.1e-5 and 5.8e-5) in 11.0 s, and on 256 harder
            queries (correlations of 0.95 in size that decay with distance,
            d = 5 and 20, 3 and 30 degrees of freedom) the largest error
            against scipy is 7.9e-5 with 1 and 8.6e-5 with 2, so 1 was
            chosen for the time.
        SHIFTS: Random shifts of the lattice. The CDF is the mean over the
            shifts, and their spread gives the error estimate.
        SHIFT_SEED: The seed of the fixed PRNG key the shifts are drawn from.
        ERROR_MULTIPLIER: The error estimate is this multiple of the standard
            error across shifts.
    """

    FIRST_STAGE_POINTS = 1024
    STAGE_GROWTH = (1.5, 2.0)
    MAX_POINTS = 131072
    ERROR_TARGET = 1e-4
    CONFIRMING_STAGES = 1
    SHIFTS = 10
    SHIFT_SEED = 0
    ERROR_MULTIPLIER = 3.0


@unique
class _PlotPairGrid(Enum):
    """Limits of a copula plot's grid of pair panels.

    Initial values: the change that measures a figure's size and drawing time
    confirms each and may tighten it.

    Attributes:
        MAX_PAIR_VARIABLES: The most variables one pair grid shows, so its
            panels stay readable. A request for more is rejected, with an
            error that states this limit; variables are never dropped
            silently. Initially 8.
        WEBGL_POINTS: The number of scatter points in a whole figure above
            which every scatter is drawn with the WebGL trace type, so a
            large samples view stays responsive. The count is the sum over
            the figure's scatter traces: the sample size times the number of
            pair panels, plus the data's row count times the number of pair
            panels when data is overlaid. Histograms and curves aren't
            counted. Initially 20,000.
    """

    MAX_PAIR_VARIABLES = 8
    WEBGL_POINTS = 20_000


@unique
class _PlotScenarios(Enum):
    """Limits and layout of a copula plot of conditioned scenarios.

    Initial values: the change that measures a figure's readability confirms
    each and may tighten it.

    Attributes:
        MAX_SCENARIOS: The most scenarios of one model drawn in one figure,
            so each scenario's curves can still be told apart. A larger batch
            is rejected. Initially 8.
        SCENARIO_COLUMNS: Panels across in a scenario's figure of curves, one
            panel per variable; further variables go on further rows.
            Initially 4.
    """

    MAX_SCENARIOS = 8
    SCENARIO_COLUMNS = 4


@unique
class _PlotResolution(Enum):
    """Default and allowed range of a pair panel's resolution.

    The resolution is the number of cells along each axis of a pair panel; its
    grid lines are equally spaced in probability across ``_PlotCurve.WINDOW``.
    Initial values: the change that measures a pair grid's time and memory
    confirms each and may tighten it.

    Attributes:
        RESOLUTION: The resolution used when the user gives none. Initially
            32.
        MIN_RESOLUTION: The smallest resolution a user may set; a smaller one
            is rejected. Initially 8.
        MAX_RESOLUTION: The largest resolution a user may set, which bounds a
            pair grid's time and memory; a larger one is rejected. Initially
            128.
    """

    RESOLUTION = 32
    MIN_RESOLUTION = 8
    MAX_RESOLUTION = 128


@unique
class _PlotSampling(Enum):
    """Default sampling settings of a copula plot's samples view.

    Used when the user gives no sampling settings, so the view is the same on
    every call. Initial values: the change that measures the samples view
    confirms each and may change it.

    Attributes:
        SAMPLE_SIZE: The default number of samples drawn and plotted.
            Initially 2,000.
        SEED: The default seed of the JAX random source the samples are drawn
            from. Initially 0.
    """

    SAMPLE_SIZE = 2_000
    SEED = 0


@unique
class _PlotCurve(Enum):
    """The probabilities a copula plot's curves and pair panels cover.

    Initial values: the change that measures a figure's drawing time confirms
    each and may change it.

    Attributes:
        WINDOW: The lowest and highest probability every curve and every
            color-mapped pair panel covers. On the variables' own scales a
            panel runs from each variable's marginal quantile at the first to
            its quantile at the second, and on the copula scale between the
            two probabilities themselves, so no curve or cell reaches outside
            a variable's support. Initially (0.001, 0.999).
        CURVE_POINTS: The number of probabilities on a curve, equally spaced
            across ``WINDOW`` with both ends included. A variable's own curve
            and a scenario's conditional curve use the same points. Initially
            201.
    """

    WINDOW = (0.001, 0.999)
    CURVE_POINTS = 201


@unique
class _PlotKernel(Enum):
    """Numerical settings of the kernels that compute a copula plot's pair grids.

    Initial values: the change that measures each kernel's accuracy, time and
    memory confirms each and may change it.

    Attributes:
        ROW_TILE: Rank rows per tile of the empirical beta pair-grid kernel,
            which sums every pair's grid in one pass over the rows. A tile
            holds one beta CDF per plotted variable, grid line and row, so
            the kernel's memory doesn't grow with the number of rows.
            Initially 4,096.
        BVT_NODES: Gauss-Legendre nodes on each sub-interval of the quadrature
            of the bivariate t CDF, which gives a Student-t copula's pair
            panels. Set from a sweep of the node count against the closed
            form and a two-dimensional quadrature, for degrees of freedom
            from 1 to 50 and correlations within +-0.999: the largest error
            was 9e-7 at 4 nodes, 9e-10 at 6 and 9e-13 at 8, so 8 holds the
            panels' absolute 1e-9 with room to spare.
        BVT_TAIL_LEVELS: Sub-intervals on each side of the t distribution's
            median that the bivariate t quadrature always splits its range
            into: their ends are the quantiles of the probabilities
            (1/2) ``BVT_GRADING_RATIO`` ** -j for j from 0 to this count less
            1, and their mirror images. The probability below the last of
            them, 4e-15, is left out of every value. Set with ``BVT_NODES``, from the same
            sweep.
        BVT_KINK_LEVELS: Sub-interval ends on each side of the point where a
            column's integrand in the bivariate t quadrature steps from 1 to
            0, at distances that grow from the step's own width by a factor
            of ``BVT_GRADING_RATIO`` each. 16 gave the same errors in the
            sweep that set ``BVT_NODES``; the rest is margin for correlations
            beyond +-0.999.
        BVT_GRADING_RATIO: The ratio between neighboring sub-interval ends of
            the bivariate t quadrature's two gradings: each is twice as far
            from where the integrand changes fastest as the one before.
    """

    ROW_TILE = 4_096
    BVT_NODES = 8
    BVT_TAIL_LEVELS = 48
    BVT_KINK_LEVELS = 32
    BVT_GRADING_RATIO = 2
