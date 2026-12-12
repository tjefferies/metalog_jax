# Copyright: Travis Jefferies 2026
"""Fit a joint distribution of metalog marginals and a copula from data.

``fit_copula`` fits one metalog marginal per column of an (n, d) sample and the
copula from the sample's ranks (Sklar 1959). Each column's marginal comes from
its entry (data-model.md § Marginal entry): settings to fit it from that column
alone, or an already-fitted metalog used unchanged (research.md R13). The
empirical beta copula (Segers, Sibuya & Tsukahara 2017) is fitted from the
columns' average ranks, and the Student-t copula (Demarta & McNeil 2005) from
the pairwise Kendall tau-b (Knight 1966), with its degrees of freedom given or
chosen by profile likelihood.

Every value check goes through ``assert_condition``, so a bad call raises an
ordinary exception, and under ``jax.jit`` (inside ``checkify.checkify``) or
``jax.vmap`` the same checks surface as checkify errors (research.md R16).

Functions:
    fit_copula: Fit metalog marginals and a copula to an (n, d) sample.
    _supported_family: Check the family and the data's shape (private).
    _check_family_options: Check df and row_stream_id suit the family (private).
    _column_entries: One marginal entry per column (private).
    _check_row_counts: Check there are enough rows for the ranks and fits (private).
    _fitted_terms: The number of terms an entry fits, or 0 if supplied (private).
    _naming_column: Add the column to a checkify error's message (private).
    _column_marginal: Check one column and fit or certify its marginal (private).
    _assert_inside_support: Check a column lies in a marginal's support (private).
    _student_t_model: The Student-t model of the padded data (private).

Example:
    >>> import numpy as np
    >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
    >>> from metalog_jax.base import MetalogParameters
    >>> from metalog_jax.copula.fit import fit_copula
    >>> data = np.random.default_rng(0).standard_normal((200, 2))
    >>> params = MetalogParameters(
    ...     boundedness=MetalogBoundedness.UNBOUNDED,
    ...     method=MetalogFitMethod.Feasible,
    ...     lower_bound=0.0, upper_bound=0.0, num_terms=3
    ... )
    >>> model = fit_copula(data, params, [101, 205])
    >>> model.dim, int(model.num_rows), int(model.row_stream_id)
    (2, 200, 206)

See Also:
    metalog_jax.copula.empirical_beta: The empirical beta model this fit builds.
    metalog_jax.copula.student_t: The Student-t model this fit builds.
    metalog_jax.metalog.fit: The fit each MetalogParameters column runs.
    metalog_jax.metalog.fit_spt_metalog: The fit each SPT column runs.

References:
    Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
    Publications de l'Institut de Statistique de l'Université de Paris, 8,
    229-231.
    Keelin, T. W. (2016). The Metalog Distributions. Decision Analysis, 13(4),
    243-277. https://doi.org/10.1287/deca.2016.0338
    Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta copula.
    Journal of Multivariate Analysis, 155, 35-51.
    https://doi.org/10.1016/j.jmva.2016.11.010
    Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
    International Statistical Review, 73(1), 111-129.
    https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
    Knight, W. R. (1966). A computer method for calculating Kendall's tau with
    ungrouped data. Journal of the American Statistical Association, 61(314),
    436-439. https://doi.org/10.1080/01621459.1966.10480879
"""

import contextlib
from collections.abc import Generator, Sequence

import chex
import jax
import jax.numpy as jnp
from jax.experimental import checkify
from jax.typing import ArrayLike

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogInputData,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.base.core import MetalogBase
from metalog_jax.copula._ranks import (
    average_ranks,
    kendall_tau_b,
    pad_rows,
    padded_row_count,
)
from metalog_jax.copula.base import _check_sizes, _validate_stream_ids
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import CopulaFamily, DegreesOfFreedomMethod
from metalog_jax.copula.student_t import (
    StudentTMetalogCopula,
    _estimate_correlation,
    _profile_df,
)
from metalog_jax.metalog import SPTMetalog, fit, fit_spt_metalog
from metalog_jax.utils import DEFAULT_Y, assert_condition

MarginalEntry = MetalogParameters | SPTMetalogParameters | MetalogBase

# The number of dimensions of one (n, d) dataset, and of a (B, n, d) batch
_DATA_NDIM = 2
_BATCHED_NDIM = 3

# The fewest rows the ranks need
_MIN_ROWS = 2

# The bounds types whose support has a finite lower or upper end
_HAS_LOWER_BOUND = frozenset(
    {MetalogBoundedness.STRICTLY_LOWER_BOUND, MetalogBoundedness.BOUNDED}
)
_HAS_UPPER_BOUND = frozenset(
    {MetalogBoundedness.STRICTLY_UPPER_BOUND, MetalogBoundedness.BOUNDED}
)


def fit_copula(
    data: ArrayLike,
    marginals: MarginalEntry | Sequence[MarginalEntry],
    variable_ids: chex.Array | Sequence[int],
    *,
    family: CopulaFamily = CopulaFamily.EMPIRICAL_BETA,
    df: float | None = None,
    row_stream_id: chex.Numeric | None = None,
) -> EmpiricalBetaMetalogCopula | StudentTMetalogCopula:
    """Fit metalog marginals and a copula to an (n, d) sample.

    Each column's marginal follows its entry (data-model.md § Marginal entry).
    A ``MetalogParameters`` is fitted with ``fit`` from
    ``MetalogInputData.from_values(column, DEFAULT_Y, False)``, an
    ``SPTMetalogParameters`` with ``fit_spt_metalog`` on the column, and a
    fitted ``Metalog`` or ``SPTMetalog`` is used unchanged once the column lies
    inside its support and it passes its feasibility certificate. A single
    entry broadcasts to every column. Each column is fitted by its own call on
    its own n values, never stacked with other columns, so a marginal doesn't
    depend on its column's position (research.md R13, R14).

    The empirical beta copula is fitted from each column's average ranks, as
    ``scipy.stats.rankdata(method="average")`` gives them, so tied data fit
    deterministically. The model stores ``DependenceEstimator.EMPIRICAL_RANKS``.

    The Student-t copula's correlation matrix comes from the exact Kendall
    tau-b of every pair of columns (Knight 1966) as rho = sin(pi tau_b / 2),
    repaired by Higham's projection when it isn't positive definite, which the
    model records in ``projected`` (research.md R8). A given ``df`` is stored as
    it is (``DegreesOfFreedomMethod.FIXED``); with ``df=None`` nu is the value
    on ``_DfGrid.VALUES`` of largest profile likelihood with the correlation
    held fixed (``PROFILE_LIKELIHOOD``, research.md R9). The model stores
    ``DependenceEstimator.KENDALL_TAU_B``.

    Before anything is fitted the data must be finite, and before a column's
    marginal is fitted or certified the column must not be constant (every row
    equal), for a fitted or a supplied marginal (FR-010).

    The function works under ``checkify.checkify(jax.jit(fit_copula,
    static_argnames=("family",)))`` and under ``jax.vmap`` over ``data``.
    Shape checks raise ``ValueError`` when the call is traced, and value checks
    surface as checkify errors (research.md R16). Under ``jax.jit`` a failed
    feasibility certificate reports the library's own message, without the
    column.

    Compilation (FR-012): the copula's rank and padding code compiles once per
    power-of-two band of n, and new data values, variable IDs and row stream
    IDs don't compile anew. Each column's marginal fit compiles as the existing
    single-variable fit does, so its quantile step compiles once per distinct
    n. These choices may compile anew: d, the family, each column's entry kind
    (``MetalogParameters``, ``SPTMetalogParameters`` or a fitted metalog), each
    marginal's bounds type, number of terms, fit method and term order, and
    whether ``df`` or ``row_stream_id`` is given. A new value of ``df`` doesn't
    compile anew.

    Args:
        data: The (n, d) finite sample, d >= 2. A (B, n, d) batch isn't
            supported yet.
        marginals: One marginal entry, broadcast to every column, or a length-d
            sequence of entries, one per column.
        variable_ids: The d distinct non-negative stream IDs, as a list, a tuple
            or an integer array. Stored as an int64 (d,) array.
        family: The copula family, ``CopulaFamily.EMPIRICAL_BETA`` or
            ``CopulaFamily.STUDENT_T``. Static under ``jax.jit``.
        df: Student-t only: a fixed nu > 0, or None to choose nu by profile
            likelihood. Must be None for the empirical beta family.
        row_stream_id: Empirical beta only: the stream ID of the row choice,
            non-negative and equal to no variable ID. Defaults to
            max(variable_ids) + 1. Must be None for the Student-t family.

    Returns:
        EmpiricalBetaMetalogCopula | StudentTMetalogCopula: The fitted model of
        ``family``.

    Raises:
        NotImplementedError: If ``data`` is a (B, n, d) batch, not supported
            yet.
        ValueError: If ``data.ndim`` isn't 2, d < 2, the number of entries or
            IDs isn't d, ``df`` is given for the empirical beta family,
            ``row_stream_id`` is given for the Student-t family, n < 2 or a
            fitted column has fewer rows than its number of terms (naming the
            column); or, on a direct call, if an ID or ``row_stream_id`` fails
            ``_validate_stream_ids``, ``df`` <= 0, the data aren't finite, or a
            column is constant or lies outside a supplied marginal's support
            (naming the column).
        checkify.JaxRuntimeError: If a marginal fails its feasibility
            certificate (naming the column on a direct call), or under
            ``jax.vmap`` if a value check fails.

    Example:
        >>> import numpy as np
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal(300)
        >>> data = np.column_stack([x, np.exp(x + rng.standard_normal(300))])
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.Feasible,
        ...     lower_bound=0.0, upper_bound=0.0, num_terms=5
        ... )
        >>> model = fit_copula(data, params, (0, 1))
        >>> model.family.name, model.estimator.name, model.ranks.shape
        ('EMPIRICAL_BETA', 'EMPIRICAL_RANKS', (512, 2))
        >>> model.variable_ids.tolist(), int(model.row_stream_id)
        ([0, 1], 2)

        The Student-t copula, with nu chosen by profile likelihood:

        >>> from metalog_jax.copula.enums import CopulaFamily, _DfGrid
        >>> model = fit_copula(data, params, (0, 1), family=CopulaFamily.STUDENT_T)
        >>> model.family.name, model.estimator.name, model.df_method.name
        ('STUDENT_T', 'KENDALL_TAU_B', 'PROFILE_LIKELIHOOD')
        >>> model.correlation.shape, bool(model.projected)
        ((2, 2), False)
        >>> float(model.df) in _DfGrid.VALUES.value
        True

    References:
        Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs
        marges. Publications de l'Institut de Statistique de l'Université de
        Paris, 8, 229-231.
        Keelin, T. W. (2016). The Metalog Distributions. Decision Analysis,
        13(4), 243-277. https://doi.org/10.1287/deca.2016.0338
        Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
        copula. Journal of Multivariate Analysis, 155, 35-51.
        https://doi.org/10.1016/j.jmva.2016.11.010
        Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
        International Statistical Review, 73(1), 111-129.
        https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
        Knight, W. R. (1966). A computer method for calculating Kendall's tau
        with ungrouped data. Journal of the American Statistical Association,
        61(314), 436-439. https://doi.org/10.1080/01621459.1966.10480879
    """  # noqa: DOC502, DOC503 -- helpers and the marginal fits raise most of these
    data = jnp.asarray(data)
    family = _supported_family(data, family)
    num_rows, dim = data.shape
    entries = _column_entries(marginals, dim)
    ids = jnp.asarray(variable_ids, dtype=jnp.int64)
    _check_sizes(dim, len(entries), ())
    if ids.shape != (dim,):
        raise ValueError(f"variable_ids must hold d = {dim} IDs, got shape {ids.shape}")
    _check_family_options(family, df, row_stream_id)
    _check_row_counts(num_rows, entries)
    student_t = family is CopulaFamily.STUDENT_T
    row = jnp.max(ids) + 1 if row_stream_id is None else row_stream_id
    _validate_stream_ids(ids, None if student_t else row)
    assert_condition(
        jnp.all(jnp.isfinite(data)), "data must be finite", error=ValueError
    )
    fitted = tuple(
        _column_marginal(data[:, column], entry, column)
        for column, entry in enumerate(entries)
    )
    # One padded shape per power-of-two band of n, so the copula's rank code
    # compiles once per band (research.md R5)
    padded, _ = pad_rows(data, padded_row_count(num_rows))
    if student_t:
        return _student_t_model(padded, num_rows, df, fitted, ids)
    return EmpiricalBetaMetalogCopula.from_ranks(
        ranks=average_ranks(padded, num_rows)[:num_rows],
        marginals=fitted,
        variable_ids=ids,
        row_stream_id=row,
    )


def _supported_family(data: jax.Array, family: CopulaFamily) -> CopulaFamily:
    """Check the family and the data's shape, which are static.

    Args:
        data: The data array.
        family: The copula family, as a member or its integer value.

    Returns:
        CopulaFamily: The family as a member.

    Raises:
        NotImplementedError: If ``data`` is a (B, n, d) batch.
        ValueError: If ``family`` isn't a ``CopulaFamily``, or ``data`` isn't an
            (n, d) matrix.
    """
    family = CopulaFamily(family)
    if data.ndim == _BATCHED_NDIM:
        raise NotImplementedError("fit_copula doesn't fit (B, n, d) batches yet")
    if data.ndim != _DATA_NDIM:
        raise ValueError(f"data must be an (n, d) matrix, got shape {data.shape}")
    return family


def _check_family_options(
    family: CopulaFamily, df: chex.Numeric | None, row_stream_id: chex.Numeric | None
) -> None:
    """Check that ``df`` and ``row_stream_id`` are given only for their family.

    Whether each is given is static, so this runs when the call is traced. The
    value of ``df`` is checked by ``StudentTMetalogCopula.from_correlation``.

    Args:
        family: The copula family.
        df: The Student-t degrees of freedom, or None.
        row_stream_id: The empirical beta row stream ID, or None.

    Raises:
        ValueError: If ``df`` is given for the empirical beta family, or
            ``row_stream_id`` for the Student-t family.
    """
    if family is CopulaFamily.EMPIRICAL_BETA and df is not None:
        raise ValueError(f"df is for the Student-t family only, got df={df!r}")
    if family is CopulaFamily.STUDENT_T and row_stream_id is not None:
        raise ValueError(
            "row_stream_id is for the empirical beta family only, got "
            f"row_stream_id={row_stream_id!r}"
        )


def _column_entries(
    marginals: MarginalEntry | Sequence[MarginalEntry], dim: int
) -> tuple[MarginalEntry, ...]:
    """Return one marginal entry per column, broadcasting a single entry.

    Args:
        marginals: One entry, or a sequence of entries.
        dim: The number of columns d.

    Returns:
        tuple: The entries, one per column; a sequence is returned as given,
        whatever its length, for the caller to check.
    """
    if isinstance(marginals, (MetalogParameters, SPTMetalogParameters, MetalogBase)):
        return (marginals,) * dim
    return tuple(marginals)


def _check_row_counts(num_rows: int, entries: Sequence[MarginalEntry]) -> None:
    """Check there are enough rows for the ranks and for each column's fit.

    n is static, so this runs when the call is traced. ``jnp.quantile`` would
    accept fewer rows than terms and silently interpolate (research.md R13).

    Args:
        num_rows: The number of rows n.
        entries: The marginal entries, one per column.

    Raises:
        ValueError: If n < 2, or a fitted column needs more rows than n,
            naming the column.
    """
    if num_rows < _MIN_ROWS:
        raise ValueError(f"fit_copula needs at least {_MIN_ROWS} rows, got {num_rows}")
    for column, entry in enumerate(entries):
        terms = _fitted_terms(entry)
        if num_rows < terms:
            raise ValueError(
                f"column {column} fits {terms} terms, which needs at least "
                f"{terms} rows, got {num_rows}"
            )


def _fitted_terms(entry: MarginalEntry) -> int:
    """Return the number of terms an entry fits, or 0 for a supplied marginal.

    Args:
        entry: The column's marginal entry.

    Returns:
        int: The number of terms the column's fit needs rows for.
    """
    if isinstance(entry, MetalogBase):
        return 0
    if isinstance(entry, SPTMetalogParameters):
        return SPTMetalog(metalog_params=entry, a=None).num_terms
    return entry.num_terms


@contextlib.contextmanager
def _naming_column(column: int) -> Generator[None, None, None]:
    """Add the column to the message of a checkify error raised inside.

    Args:
        column: The column's zero-based index.

    Yields:
        None: Control returns to the block inside.

    Raises:
        checkify.JaxRuntimeError: The error raised inside, its message prefixed
            with the column.
    """
    try:
        yield
    except checkify.JaxRuntimeError as exc:
        raise checkify.JaxRuntimeError(f"column {column}: {exc}") from exc


def _column_marginal(
    values: jax.Array, entry: MarginalEntry, column: int
) -> MetalogBase:
    """Check one column, then fit its marginal or certify the supplied one.

    Args:
        values: The column's n values.
        entry: The column's marginal entry.
        column: The column's zero-based index, for the messages.

    Returns:
        MetalogBase: The column's marginal.

    Raises:
        ValueError: On a direct call, if the column is constant or lies
            outside a supplied marginal's support.
        checkify.JaxRuntimeError: If the marginal fails its certificate, or
            under ``jax.vmap`` if a check fails.
    """  # noqa: DOC502 -- assert_condition and the marginal fits raise these
    assert_condition(
        jnp.max(values) > jnp.min(values),
        "column {} is constant: every row is {}",
        column,
        values[0],
        error=ValueError,
    )
    if isinstance(entry, MetalogBase):
        _assert_inside_support(values, entry, column)
        with _naming_column(column):
            entry.assert_fitted()
        return entry
    with _naming_column(column):
        if isinstance(entry, SPTMetalogParameters):
            return fit_spt_metalog(values, entry)
        return fit(MetalogInputData.from_values(values, DEFAULT_Y, False), entry)


def _assert_inside_support(
    values: jax.Array, marginal: MetalogBase, column: int
) -> None:
    """Check that a column lies strictly inside a supplied marginal's support.

    Args:
        values: The column's n values.
        marginal: The supplied fitted marginal.
        column: The column's zero-based index, for the message.

    Raises:
        ValueError: On a direct call, if a value is at or past a finite bound.
        checkify.JaxRuntimeError: Under ``jax.vmap``, for the same values.
    """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
    unbounded_below = marginal.boundedness not in _HAS_LOWER_BOUND
    unbounded_above = marginal.boundedness not in _HAS_UPPER_BOUND
    above_lower = unbounded_below | (values > marginal.lower_bound)
    below_upper = unbounded_above | (values < marginal.upper_bound)
    inside = above_lower & below_upper
    assert_condition(
        jnp.all(inside),
        "column {} has values outside its supplied marginal's support",
        column,
        error=ValueError,
    )


def _student_t_model(
    padded: jax.Array,
    num_rows: int,
    df: chex.Numeric | None,
    marginals: tuple[MetalogBase, ...],
    variable_ids: jax.Array,
) -> StudentTMetalogCopula:
    """Fit the Student-t copula to padded data and join it to the marginals.

    The correlation comes from the tau-b matrix (research.md R8). A constant
    column would make it NaN, so the caller rejects constant columns first.
    With ``df`` None, nu is the profile-likelihood choice (research.md R9).

    Args:
        padded: The (n_pad, d) padded data, real rows first.
        num_rows: The true row count n.
        df: A fixed nu, or None to choose it by profile likelihood.
        marginals: The d fitted marginals, in column order.
        variable_ids: The (d,) int64 stream IDs.

    Returns:
        StudentTMetalogCopula: The fitted model.

    Raises:
        ValueError: On a direct call, if ``df`` <= 0.
        checkify.JaxRuntimeError: Under ``jax.vmap``, for the same value.
    """  # noqa: DOC502 -- from_correlation raises these through assert_condition
    correlation, projected = _estimate_correlation(kendall_tau_b(padded, num_rows))
    df_method = DegreesOfFreedomMethod.FIXED
    if df is None:
        df_method = DegreesOfFreedomMethod.PROFILE_LIKELIHOOD
        df, _ = _profile_df(average_ranks(padded, num_rows), num_rows, correlation)
    return StudentTMetalogCopula.from_correlation(
        correlation=correlation,
        df=df,
        df_method=df_method,
        projected=projected,
        marginals=marginals,
        variable_ids=variable_ids,
    )
