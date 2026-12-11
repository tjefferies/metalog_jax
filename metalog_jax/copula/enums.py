# Copyright: Travis Jefferies 2026
"""Enumeration types for the metalog copulas.

The public enums choose a copula family, its dependence estimator, how its
degrees of freedom are chosen and how each variable is conditioned. They are
saved by integer value, so a member's value never changes.

The private tuning Enums hold every numerical setting of the copula code: block
sizes, iteration counts, grids, floors and clamps. Each is ``@unique``, so two
members with equal values can't become aliases of each other, and is read
through ``.value``. Their values may change between releases, because saved
files don't depend on them, except for the two floors in ``_Floors`` that load
checks saved files against.

Classes:
    CopulaFamily: Copula families (EMPIRICAL_BETA, STUDENT_T).
    DependenceEstimator: How the dependence is estimated (EMPIRICAL_RANKS,
        KENDALL_TAU_B).
    DegreesOfFreedomMethod: How the Student-t degrees of freedom are chosen
        (FIXED, PROFILE_LIKELIHOOD).
    ConditionMode: How a variable is conditioned (FREE, EQUAL, INTERVAL).

Example:
    >>> from metalog_jax.copula.enums import CopulaFamily
    >>> CopulaFamily.STUDENT_T.value
    1
    >>> CopulaFamily.from_value(0)
    <CopulaFamily.EMPIRICAL_BETA: 0>

See Also:
    metalog_jax.base.enums: CustomIntEnum, the base of the public enums, and the
        marginal library's own enums.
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

    Work runs through fixed-size tiles, padded to a whole tile, so a point
    evaluated alone gives the same result as the same point inside a batch.

    Attributes:
        QUERY: Query points per tile of every evaluator and its marginal
            conversions.
        ROW: Rank rows per tile of the empirical beta density; an online
            logsumexp across row tiles keeps memory at O(QUERY x ROW).
        CDF_QUERY: Query points per tile of the Student-t CDF.
        TAU_PAIRS: Variable pairs per tile of the Kendall tau-b computation.
    """

    QUERY = 256
    ROW = 4096
    CDF_QUERY = 64
    TAU_PAIRS = 32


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
    """Iteration counts of the inverse regularized incomplete beta function.

    Attributes:
        HALLEY_STEPS: Halley steps from the starting point.
        BISECTION_FALLBACK: Bisection steps used where Halley's method leaves
            its bracket.
    """

    HALLEY_STEPS = 12
    BISECTION_FALLBACK = 64


@unique
class _InverseGamma(Enum):
    """Iteration counts of the inverse regularized lower incomplete gamma function.

    Attributes:
        HALLEY_STEPS: Halley steps from the starting point.
        BISECTION_FALLBACK: Bisection steps used where Halley's method leaves
            its bracket.
    """

    HALLEY_STEPS = 12
    BISECTION_FALLBACK = 64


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
class _UniformClamp(Enum):
    """Clamp that keeps uniforms inside the open interval (0, 1).

    Attributes:
        EPS: Uniforms are clamped to [EPS, 1 - EPS] before any quantile
            transform, and copula-scale logits to +-logit(EPS). Identical to
            ``2.0**-53``, the float64 spacing just below 1, so 1 - EPS is the
            largest float64 below 1.
    """

    EPS = 2.0**-53


@unique
class _MvtCdf(Enum):
    """Settings of the randomized lattice rule for the multivariate t CDF.

    A rank-1 Richtmyer lattice with antithetic pairs, randomized by SHIFTS
    shifts drawn from the fixed key SHIFT_SEED, so results are deterministic
    (Genz & Bretz 2002). POINTS and SHIFTS are placeholders until a sweep sizes
    them so that the error estimate and the error against scipy are at most
    1e-4 for d up to 20. Members need distinct values, so neither may equal
    SHIFT_SEED or ERROR_MULTIPLIER.

    Attributes:
        POINTS: Lattice points per shift (placeholder).
        SHIFTS: Random shifts of the lattice (placeholder).
        SHIFT_SEED: The seed of the fixed PRNG key the shifts are drawn from.
        ERROR_MULTIPLIER: The error estimate is this multiple of the standard
            error across shifts.
    """

    POINTS = 2048
    SHIFTS = 10
    SHIFT_SEED = 0
    ERROR_MULTIPLIER = 3.0
