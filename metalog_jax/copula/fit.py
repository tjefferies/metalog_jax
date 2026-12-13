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

A (B, n, d) batch of samples is fitted in one call and gives a batched model.
On a direct call the batch is ``jax.vmap`` of the fit of one dataset; inside a
transform it is ``lax.map`` of that fit, one dataset after another. Either way
the batch is all or nothing (FR-011).

Every value check goes through ``assert_condition``, so a bad call raises an
ordinary exception, and under ``jax.jit`` (inside ``checkify.checkify``) or
``jax.vmap`` the same checks surface as checkify errors (research.md R16).

Compilation (FR-012). This is the one full statement of what compiles anew in
``metalog_jax.copula``; each method's docstring names the arguments that apply
to it and points here. The data never extend the shapes of the copula's
kernels: the rows are padded to a power-of-two band (``_RankPadding``), and the
queries, rows and lattice points are worked through in tiles of fixed size
(``_Blocks``).

Nothing compiles anew for new data values, new variable IDs, a new value of
``row_stream_id`` or ``df``, new seeds or HDR coordinates, a new pattern of
condition modes, or new condition values and bounds. A new row count n in a
band already seen compiles none of the copula's own kernels (ranks, tau-b, the
profile likelihood, densities, CDFs, sampling, conditioning), so a model fitted
at that n is evaluated, sampled and conditioned without compiling anything.

A new n does compile, on a direct ``fit_copula`` call, the steps that take the
unpadded (n, d) data. Each fitted column's marginal quantile step compiles as
the existing single-variable fit compiles it, once per distinct n, the
recorded exception to compiled shapes the data can't extend. So do the short
steps before the padding (the finite and constant-column checks, the column
slices, a supplied marginal's support check, the padding itself). A supplied,
already-fitted marginal has no quantile step.

These sizes and choices the caller makes may compile anew, as elsewhere in the
library:

- the power-of-two band of n, the dimension d and the family;
- the batch size B of a (B, n, d) fit or of a batched model, and the number K
  of conditions in a (K, d) batch of conditions;
- the shape of an evaluator's points, their number and batch shape: each
  evaluator is one compiled program per shape, with its fixed-size tiles
  inside;
- the sample size ``size``, which is static, the random source (the type of
  ``prng_params``: jax.random or HDR), and the number of seeds or HDR
  coordinates under ``jax.vmap``;
- each column's marginal entry kind (``MetalogParameters``,
  ``SPTMetalogParameters`` or a fitted metalog), and each marginal's bounds
  type, number of terms, fit method and term order: static fields, so the
  model's methods compile anew for them too;
- whether ``df`` or ``row_stream_id`` is given (``df`` sets the static
  ``df_method``, so a model fitted with ``df`` and one fitted without it
  compile their methods apart), and an input array's dtype (or weak type).

Inside a caller's ``jax.jit`` nothing here compiles on its own: the caller's
function compiles once for each set of argument shapes, dtypes and static
values, so data at a new n compile it again, as any new input shape does, and
new values don't.

Classes:
    _CopulaOptions: What a copula is fitted with beside data and entries (private).

Functions:
    fit_copula: Fit metalog marginals and a copula to a sample or a batch of samples.
    _fit_dataset: Fit one (n, d) dataset (private).
    _fit_batch: Fit a (B, n, d) batch on a direct call, vmapped (private).
    _batch_marginals: Check and fit a batch's marginals, all or nothing (private).
    _fit_batch_in_turn: Fit a (B, n, d) batch inside a transform (private).
    _dataset_marginals: Check one dataset and fit its marginals (private).
    _copula_model: Fit one checked dataset's copula (private).
    _supported_family: Check the family and the data's dimensions (private).
    _check_family_options: Check df and row_stream_id suit the family (private).
    _column_entries: One marginal entry per column (private).
    _check_entry_kinds: Check every entry is of a kind fit_copula takes (private).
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
from typing import NamedTuple

import chex
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import checkify
from jax.typing import ArrayLike

from metalog_jax.base import (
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
from metalog_jax.copula.base import (
    _HAS_LOWER_END,
    _HAS_UPPER_END,
    _check_sizes,
    _is_traced,
    _validate_stream_ids,
)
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

# The kinds of marginal entry a column takes, for isinstance
_ENTRY_KINDS = (MetalogParameters, SPTMetalogParameters, MetalogBase)

# The number of dimensions of one (n, d) dataset, and of a (B, n, d) batch
_DATA_NDIM = 2
_BATCHED_NDIM = 3

# The fewest rows the ranks need
_MIN_ROWS = 2


def fit_copula(
    data: ArrayLike,
    marginals: MarginalEntry | Sequence[MarginalEntry],
    variable_ids: chex.Array | Sequence[int],
    *,
    family: CopulaFamily = CopulaFamily.EMPIRICAL_BETA,
    df: float | None = None,
    row_stream_id: chex.Numeric | None = None,
) -> EmpiricalBetaMetalogCopula | StudentTMetalogCopula:
    """Fit metalog marginals and a copula to an (n, d) sample, or a batch of them.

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

    A (B, n, d) array is a batch of B datasets that share n and d, and gives
    a batched model: the model of one dataset with a leading B axis on every
    leaf. The entries, the IDs, ``df`` and ``row_stream_id`` are shared, and a
    supplied marginal is repeated B times. Each slice is the fit of its dataset
    alone: its copula parameters (the ranks, or the correlation and nu) are
    identical, bit for bit on one backend, platform and set of library
    versions, and its marginal coefficients are within 1e-7 of the largest
    coefficient, the Feasible solver's tolerance across batch sizes (FR-011,
    research.md R22). Call a batched model's methods through ``jax.vmap`` over
    the model, except ``condition``, which takes the batched model directly
    and returns a scenario of every fit, itself used through ``jax.vmap``. A
    batched model can't be serialized.

    A batched fit is all or nothing. If any dataset fails a check or gives a
    marginal that fails its certificate, the call raises the error that
    dataset gives alone, of the same type and with the same message, and
    returns no model. On a direct call the batch is ``jax.vmap`` of the fit of
    one dataset; when it fails, the datasets are checked and their marginals
    fitted one at a time until the first failing one raises.

    The function works under ``checkify.checkify(jax.jit(fit_copula,
    static_argnames=("family",)))`` and under ``jax.vmap`` over ``data``.
    Shape checks raise ``ValueError``, and ``marginals`` or an entry of no
    accepted kind ``TypeError``, when the call is traced, and value checks
    surface as checkify errors (research.md R16). Under ``jax.jit`` a failed
    feasibility certificate reports the library's own message, without the
    column, for a fitted column and for a supplied marginal passed in as an
    argument. A supplied marginal the jitted function closes over is
    certified when the call is traced, and fails with a direct call's error,
    naming the column. A batch inside a transform is fitted one dataset after
    another (``lax.map``), because ``checkify`` can't functionalize a vmapped
    Feasible or Lasso fit; its one error says that some dataset failed, with
    that dataset's message.

    Compilation (FR-012; the module docstring has the whole statement): the
    copula's kernels compile once per power-of-two band of n, and new data
    values, variable IDs and values of ``row_stream_id`` or ``df`` compile
    nothing. A new n in a band compiles each fitted column's marginal quantile
    step, as the existing single-variable fit does, and the short steps that
    read the data before they are padded (the finite and constant-column
    checks, the column slices, a supplied marginal's support check, the
    padding), and nothing in the copula's own kernels. These choices may
    compile anew: the band of n, d, the batch size B, the family, each
    column's entry kind (``MetalogParameters``, ``SPTMetalogParameters`` or a
    fitted metalog), each marginal's bounds type, number of terms, fit method
    and term order, the data's dtype (or weak type), and whether ``df`` or
    ``row_stream_id`` is given.

    Args:
        data: The (n, d) finite sample, d >= 2, or a (B, n, d) batch of B such
            samples.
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
        ``family``; for a (B, n, d) batch, the batched model of the B fits.

    Raises:
        ValueError: If ``data.ndim`` isn't 2 or 3, d < 2, the number of entries or
            IDs isn't d, ``df`` is given for the empirical beta family,
            ``row_stream_id`` is given for the Student-t family, n < 2 or a
            fitted column has fewer rows than its number of terms (naming the
            column); or, on a direct call, if an ID or ``row_stream_id`` fails
            ``_validate_stream_ids``, ``df`` <= 0, the data aren't finite, or a
            column is constant or lies outside a supplied marginal's support
            (naming the column). For a batch, the error of the first dataset
            that fails alone.
        TypeError: If ``marginals`` is neither an entry nor a sequence of
            entries, or a marginal entry isn't a ``MetalogParameters``, an
            ``SPTMetalogParameters`` or a fitted metalog (naming the column),
            also when the call is traced.
        checkify.JaxRuntimeError: If a marginal fails its feasibility
            certificate (naming the column on a direct call, or under
            ``jax.jit`` for a supplied marginal the jitted function closes
            over; for a batch, the error of the first dataset that fails
            alone), or under ``jax.vmap`` if a value check fails.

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

        A batch of 4 datasets in one call. Every leaf of the model has a
        leading axis of 4, and ``jax.vmap`` over the model calls a method on
        each fit:

        >>> import jax
        >>> batch = np.stack([data, data[::-1], 2.0 * data, data + 1.0])
        >>> models = fit_copula(batch, params, (0, 1))
        >>> models.ranks.shape, models.variable_ids.shape, models.marginals[0].a.shape
        ((4, 512, 2), (4, 2), (4, 5))
        >>> jax.vmap(lambda model: model.logpdf(data[:3]))(models).shape
        (4, 3)

        One bad dataset fails the whole batch, with the error it gives alone:

        >>> batch[2, :, 1] = 0.25
        >>> fit_copula(batch, params, (0, 1))
        Traceback (most recent call last):
            ...
        ValueError: column 1 is constant: every row is 0.25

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
    num_rows, dim = data.shape[-2:]
    entries = _column_entries(marginals, dim)
    ids = jnp.asarray(variable_ids, dtype=jnp.int64)
    _check_sizes(dim, len(entries), ())
    _check_entry_kinds(entries)
    if ids.shape != (dim,):
        raise ValueError(f"variable_ids must hold d = {dim} IDs, got shape {ids.shape}")
    _check_family_options(family, df, row_stream_id)
    _check_row_counts(num_rows, entries)
    row = None
    if family is CopulaFamily.EMPIRICAL_BETA:
        row = jnp.max(ids) + 1 if row_stream_id is None else row_stream_id
    _validate_stream_ids(ids, row)
    options = _CopulaOptions(family, df, ids, row)
    if data.ndim == _DATA_NDIM:
        return _fit_dataset(data, entries, options)
    if _is_traced(data, entries, options):
        return _fit_batch_in_turn(data, entries, options)
    return _fit_batch(data, entries, options)


class _CopulaOptions(NamedTuple):
    """What a copula is fitted with, beside the data and the marginal entries.

    Attributes:
        family: The copula family.
        df: Student-t only: a fixed nu, or None to choose it by profile
            likelihood.
        variable_ids: The (d,) int64 stream IDs.
        row_stream_id: The empirical beta row stream ID; None for the
            Student-t family.
    """

    family: CopulaFamily
    df: chex.Numeric | None
    variable_ids: jax.Array
    row_stream_id: chex.Numeric | None


def _fit_dataset(
    data: jax.Array, entries: tuple[MarginalEntry, ...], options: _CopulaOptions
) -> EmpiricalBetaMetalogCopula | StudentTMetalogCopula:
    """Fit one (n, d) dataset: its marginals, then its copula.

    Args:
        data: The (n, d) data.
        entries: The marginal entries, one per column.
        options: The family and what it is fitted with.

    Returns:
        EmpiricalBetaMetalogCopula | StudentTMetalogCopula: The fitted model.

    Raises:
        ValueError: On a direct call, if a value check fails.
        checkify.JaxRuntimeError: If a marginal fails its certificate, or under
            a transform if a value check fails.
    """  # noqa: DOC502 -- assert_condition and the marginal fits raise these
    return _copula_model(data, _dataset_marginals(data, entries), options)


def _fit_batch(
    data: jax.Array, entries: tuple[MarginalEntry, ...], options: _CopulaOptions
) -> EmpiricalBetaMetalogCopula | StudentTMetalogCopula:
    """Fit a (B, n, d) batch on a direct call, as ``jax.vmap`` of the 2-D path.

    The marginals come first, all or nothing (``_batch_marginals``). The
    copulas then can't fail: the data are finite and no column is constant.

    Args:
        data: The (B, n, d) data, concrete.
        entries: The marginal entries, one per column, shared by every dataset.
        options: The family and what it is fitted with.

    Returns:
        EmpiricalBetaMetalogCopula | StudentTMetalogCopula: The batched model,
        every leaf with a leading B axis.

    Raises:
        ValueError: If a dataset fails a value check, as that dataset alone.
        checkify.JaxRuntimeError: If a dataset's marginal fails its
            certificate, as that dataset alone.
    """  # noqa: DOC502 -- _batch_marginals raises the failing dataset's error
    fitted = _batch_marginals(data, entries)
    return jax.vmap(lambda one, marginals: _copula_model(one, marginals, options))(
        data, fitted
    )


def _batch_marginals(
    data: jax.Array, entries: tuple[MarginalEntry, ...]
) -> tuple[MetalogBase, ...]:
    """Check every dataset of a batch and fit its marginals, all or nothing.

    ``jax.vmap`` of ``_dataset_marginals`` runs every dataset's checks, fits
    and certificates at once, and raises one checkify error if any of them
    fails in any dataset. The datasets are then checked and fitted alone, in
    order, so the first one that fails raises the error it gives alone, of the
    same type and with the same message (FR-011). Only a failed batch pays for
    that second pass.

    Args:
        data: The (B, n, d) data, concrete.
        entries: The marginal entries, one per column.

    Returns:
        tuple[MetalogBase, ...]: The d marginals, every leaf with a leading B
        axis; a supplied marginal is repeated B times.

    Raises:
        ValueError: If a dataset isn't finite, has a constant column or lies
            outside a supplied marginal's support, as that dataset alone.
        checkify.JaxRuntimeError: If a dataset's marginal fails its
            certificate, as that dataset alone; or the batch's own error, if
            no dataset fails alone.
    """  # noqa: DOC502, DOC503 -- _dataset_marginals raises the failing dataset's error
    try:
        return jax.vmap(lambda one: _dataset_marginals(one, entries))(data)
    except checkify.JaxRuntimeError:
        for one in data:
            _dataset_marginals(one, entries)
        # The solver rounds a batch differently from one dataset, so a fit on
        # the edge of its certificate can fail only here: still no partial batch
        raise


def _fit_batch_in_turn(
    data: jax.Array, entries: tuple[MarginalEntry, ...], options: _CopulaOptions
) -> EmpiricalBetaMetalogCopula | StudentTMetalogCopula:
    """Fit a (B, n, d) batch inside a transform, one dataset after another.

    ``checkify`` can't functionalize a ``jax.vmap`` of a ``lax.while_loop``,
    and the Feasible and Lasso marginal fits are such loops, so a traced batch
    isn't vmapped: ``lax.map`` runs the 2-D fit on each dataset in turn. Each
    fit's checks are functionalized where they run, and one check after the
    map fails if any dataset's did, so the caller's ``checkify.checkify`` gets
    one error for the batch and no model is used without it (FR-011).

    Args:
        data: The (B, n, d) data.
        entries: The marginal entries, one per column, shared by every dataset.
        options: The family and what it is fitted with.

    Returns:
        EmpiricalBetaMetalogCopula | StudentTMetalogCopula: The batched model,
        every leaf with a leading B axis.

    Raises:
        checkify.JaxRuntimeError: Through the caller's ``checkify.checkify``,
            if any dataset fails a value check or a certificate.
    """  # noqa: DOC502 -- check_error raises it once the caller functionalizes it
    checked_fit = checkify.checkify(lambda one: _fit_dataset(one, entries, options))
    error, model = lax.map(checked_fit, data)
    checkify.check_error(error)
    return model


def _dataset_marginals(
    data: jax.Array, entries: tuple[MarginalEntry, ...]
) -> tuple[MetalogBase, ...]:
    """Check one dataset is finite, then check and fit each column's marginal.

    Args:
        data: The (n, d) data.
        entries: The marginal entries, one per column.

    Returns:
        tuple[MetalogBase, ...]: The d marginals, in column order.

    Raises:
        ValueError: On a direct call, if the data aren't finite, or a column is
            constant or lies outside a supplied marginal's support.
        checkify.JaxRuntimeError: If a marginal fails its certificate, or under
            a transform if a value check fails.
    """  # noqa: DOC502 -- assert_condition and the marginal fits raise these
    assert_condition(
        jnp.all(jnp.isfinite(data)), "data must be finite", error=ValueError
    )
    return tuple(
        _column_marginal(data[:, column], entry, column)
        for column, entry in enumerate(entries)
    )


def _copula_model(
    data: jax.Array, marginals: tuple[MetalogBase, ...], options: _CopulaOptions
) -> EmpiricalBetaMetalogCopula | StudentTMetalogCopula:
    """Fit the copula of one checked dataset and join it to its marginals.

    The data are padded to one shape per power-of-two band of n, and every
    step after the padding reads that shape with n as a value, so the copula's
    own code compiles once per band (research.md R5).

    Args:
        data: The (n, d) finite data, no column constant.
        marginals: The d fitted marginals, in column order.
        options: The family and what it is fitted with.

    Returns:
        EmpiricalBetaMetalogCopula | StudentTMetalogCopula: The fitted model.

    Raises:
        ValueError: On a direct call, if ``df`` <= 0.
        checkify.JaxRuntimeError: Under a transform, for the same value.
    """  # noqa: DOC502 -- from_correlation raises these through assert_condition
    num_rows = data.shape[0]
    padded, _ = pad_rows(data, padded_row_count(num_rows))
    if options.family is CopulaFamily.STUDENT_T:
        return _student_t_model(padded, num_rows, marginals, options)
    return EmpiricalBetaMetalogCopula._from_padded_ranks(
        average_ranks(padded, num_rows),
        num_rows,
        marginals=marginals,
        variable_ids=options.variable_ids,
        row_stream_id=options.row_stream_id,
    )


def _supported_family(data: jax.Array, family: CopulaFamily) -> CopulaFamily:
    """Check the family and the data's number of dimensions, which are static.

    Args:
        data: The data array.
        family: The copula family, as a member or its integer value.

    Returns:
        CopulaFamily: The family as a member.

    Raises:
        ValueError: If ``family`` isn't a ``CopulaFamily``, or ``data`` isn't an
            (n, d) matrix or a (B, n, d) batch.
    """
    family = CopulaFamily(family)
    if data.ndim not in (_DATA_NDIM, _BATCHED_NDIM):
        raise ValueError(
            f"data must be an (n, d) matrix or a (B, n, d) batch, got shape "
            f"{data.shape}"
        )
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

    Whether ``marginals`` is an entry or a sequence is static, so this runs
    when the call is traced.

    Args:
        marginals: One entry, or a sequence of entries.
        dim: The number of columns d.

    Returns:
        tuple: The entries, one per column; a sequence is returned as given,
        whatever its length and whatever its items, for the caller to check.

    Raises:
        TypeError: If ``marginals`` is neither an entry nor a sequence; a
            string isn't taken as a sequence.
    """
    if isinstance(marginals, _ENTRY_KINDS):
        return (marginals,) * dim
    if not isinstance(marginals, Sequence) or isinstance(marginals, str | bytes):
        raise TypeError(
            f"marginals is of type {type(marginals).__name__}; it must be a "
            "MetalogParameters, SPTMetalogParameters or a fitted metalog "
            "(MetalogBase), or a sequence of them, one per column"
        )
    return tuple(marginals)


def _check_entry_kinds(entries: Sequence[object]) -> None:
    """Check that every entry is of a kind ``fit_copula`` takes.

    The entries are static or pytree structure, never traced values, so this
    runs when the call is traced.

    Args:
        entries: The marginal entries, one per column.

    Raises:
        TypeError: If an entry isn't a ``MetalogParameters``, an
            ``SPTMetalogParameters`` or a fitted metalog, naming the column.
    """
    for column, entry in enumerate(entries):
        if not isinstance(entry, _ENTRY_KINDS):
            raise TypeError(
                f"column {column} has a marginal entry of type "
                f"{type(entry).__name__}; an entry must be a MetalogParameters, "
                "SPTMetalogParameters or a fitted metalog (MetalogBase)"
            )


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
        # A marginal whose leaves are concrete, as when a caller's jax.jit
        # closes over it, is certified when the call is traced, so its error
        # names the column as on a direct call
        with _naming_column(column), jax.ensure_compile_time_eval():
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
    unbounded_below = marginal.boundedness not in _HAS_LOWER_END
    unbounded_above = marginal.boundedness not in _HAS_UPPER_END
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
    marginals: tuple[MetalogBase, ...],
    options: _CopulaOptions,
) -> StudentTMetalogCopula:
    """Fit the Student-t copula to padded data and join it to the marginals.

    The correlation comes from the tau-b matrix (research.md R8). A constant
    column would make it NaN, so the caller rejects constant columns first.
    With ``options.df`` None, nu is the profile-likelihood choice (research.md
    R9).

    Args:
        padded: The (n_pad, d) padded data, real rows first.
        num_rows: The true row count n.
        marginals: The d fitted marginals, in column order.
        options: The stream IDs, and a fixed nu or None to choose it by profile
            likelihood.

    Returns:
        StudentTMetalogCopula: The fitted model.

    Raises:
        ValueError: On a direct call, if ``df`` <= 0.
        checkify.JaxRuntimeError: Under ``jax.vmap``, for the same value.
    """  # noqa: DOC502 -- from_correlation raises these through assert_condition
    correlation, projected = _estimate_correlation(kendall_tau_b(padded, num_rows))
    df, df_method = options.df, DegreesOfFreedomMethod.FIXED
    if df is None:
        df_method = DegreesOfFreedomMethod.PROFILE_LIKELIHOOD
        df, _ = _profile_df(average_ranks(padded, num_rows), num_rows, correlation)
    return StudentTMetalogCopula.from_correlation(
        correlation=correlation,
        df=df,
        df_method=df_method,
        projected=projected,
        marginals=marginals,
        variable_ids=options.variable_ids,
    )
