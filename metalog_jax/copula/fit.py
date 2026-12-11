# Copyright: Travis Jefferies 2026
"""Fit a joint distribution of metalog marginals and a copula from data.

``fit_copula`` fits one metalog marginal per column of an (n, d) sample and the
copula from the sample's ranks (Sklar 1959). Each column's marginal comes from
its entry (data-model.md § Marginal entry): settings to fit it from that column
alone, or an already-fitted metalog used unchanged (research.md R13). The
empirical beta copula (Segers, Sibuya & Tsukahara 2017) is fitted from the
columns' average ranks.

Every value check goes through ``assert_condition``, so a bad call raises an
ordinary exception, and under ``jax.jit`` (inside ``checkify.checkify``) or
``jax.vmap`` the same checks surface as checkify errors (research.md R16).

Functions:
    fit_copula: Fit metalog marginals and a copula to an (n, d) sample.
    _supported_family: Check the family and the data's shape (private).
    _column_entries: One marginal entry per column (private).
    _check_row_counts: Check there are enough rows for the ranks and fits (private).
    _fitted_terms: The number of terms an entry fits, or 0 if supplied (private).
    _naming_column: Add the column to a checkify error's message (private).
    _column_marginal: Check one column and fit or certify its marginal (private).
    _assert_inside_support: Check a column lies in a marginal's support (private).
    _average_ranks: The data's average ranks, ranked over padded rows (private).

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
from metalog_jax.copula._ranks import average_ranks, pad_rows, padded_row_count
from metalog_jax.copula.base import _check_sizes, _validate_stream_ids
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import CopulaFamily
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
) -> EmpiricalBetaMetalogCopula:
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
    whether ``df`` or ``row_stream_id`` is given.

    Args:
        data: The (n, d) finite sample, d >= 2. A (B, n, d) batch isn't
            supported yet.
        marginals: One marginal entry, broadcast to every column, or a length-d
            sequence of entries, one per column.
        variable_ids: The d distinct non-negative stream IDs, as a list, a tuple
            or an integer array. Stored as an int64 (d,) array.
        family: The copula family. Only ``CopulaFamily.EMPIRICAL_BETA`` is
            fitted so far. Static under ``jax.jit``.
        df: Student-t degrees of freedom; must be None for the empirical beta
            family.
        row_stream_id: The stream ID of the empirical beta row choice,
            non-negative and equal to no variable ID. Defaults to
            max(variable_ids) + 1.

    Returns:
        EmpiricalBetaMetalogCopula: The fitted model.

    Raises:
        NotImplementedError: If ``family`` is ``STUDENT_T`` or ``data`` is a
            (B, n, d) batch, both not supported yet.
        ValueError: If ``data.ndim`` isn't 2, d < 2, the number of entries or
            IDs isn't d, ``df`` is given, n < 2 or a fitted column has fewer
            rows than its number of terms (naming the column); or, on a direct
            call, if an ID or ``row_stream_id`` fails ``_validate_stream_ids``,
            the data aren't finite, or a column is constant or lies outside a
            supplied marginal's support (naming the column).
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

    References:
        Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs
        marges. Publications de l'Institut de Statistique de l'Université de
        Paris, 8, 229-231.
        Keelin, T. W. (2016). The Metalog Distributions. Decision Analysis,
        13(4), 243-277. https://doi.org/10.1287/deca.2016.0338
        Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
        copula. Journal of Multivariate Analysis, 155, 35-51.
        https://doi.org/10.1016/j.jmva.2016.11.010
    """  # noqa: DOC502, DOC503 -- helpers and the marginal fits raise most of these
    data = jnp.asarray(data)
    _supported_family(data, family)
    num_rows, dim = data.shape
    entries = _column_entries(marginals, dim)
    ids = jnp.asarray(variable_ids, dtype=jnp.int64)
    _check_sizes(dim, len(entries), ())
    if ids.shape != (dim,):
        raise ValueError(f"variable_ids must hold d = {dim} IDs, got shape {ids.shape}")
    if df is not None:
        raise ValueError(f"df is for the Student-t family only, got df={df!r}")
    _check_row_counts(num_rows, entries)
    row = jnp.max(ids) + 1 if row_stream_id is None else row_stream_id
    _validate_stream_ids(ids, row)
    assert_condition(
        jnp.all(jnp.isfinite(data)), "data must be finite", error=ValueError
    )
    fitted = tuple(
        _column_marginal(data[:, column], entry, column)
        for column, entry in enumerate(entries)
    )
    return EmpiricalBetaMetalogCopula.from_ranks(
        ranks=_average_ranks(data),
        marginals=fitted,
        variable_ids=ids,
        row_stream_id=row,
    )


def _supported_family(data: jax.Array, family: CopulaFamily) -> None:
    """Check the family and the data's shape, which are static.

    Args:
        data: The data array.
        family: The copula family.

    Raises:
        NotImplementedError: If ``family`` isn't ``EMPIRICAL_BETA``, or ``data``
            is a (B, n, d) batch.
        ValueError: If ``data`` isn't an (n, d) matrix.
    """
    if CopulaFamily(family) is not CopulaFamily.EMPIRICAL_BETA:
        raise NotImplementedError(f"fit_copula doesn't fit {family!r} yet")
    if data.ndim == _BATCHED_NDIM:
        raise NotImplementedError("fit_copula doesn't fit (B, n, d) batches yet")
    if data.ndim != _DATA_NDIM:
        raise ValueError(f"data must be an (n, d) matrix, got shape {data.shape}")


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


def _average_ranks(data: jax.Array) -> jax.Array:
    """Return the data's average ranks, ranked over a padded copy.

    The rows are padded to ``padded_row_count(n)``, read from
    ``_RankPadding.MIN_ROWS`` at call time, so the rank kernel's shape is one
    per power-of-two band of n.

    Args:
        data: The (n, d) data.

    Returns:
        jax.Array: The (n, d) float64 average ranks, unpadded.
    """
    num_rows = data.shape[0]
    padded, _ = pad_rows(data, padded_row_count(num_rows))
    return average_ranks(padded, num_rows)[:num_rows]
