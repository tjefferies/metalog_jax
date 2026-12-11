# Copyright: Travis Jefferies 2026
"""The empirical beta copula joined to metalog marginals.

The empirical beta copula (Segers, Sibuya & Tsukahara 2017) smooths the
empirical copula of n rows of data: row i contributes the product, over the d
variables, of Beta(R_ij, n + 1 - R_ij) distributions, where R_ij is the row's
rank in column j. The model keeps the data's average ranks, padded to a
power-of-two row count so every n in one band shares a compiled shape, and two
per-model constants that the kernels read: each row's sum of log beta functions
and the rank lattice's constants (research.md R6, R21).

Every model is built through ``EmpiricalBetaMetalogCopula.from_ranks``, which
``fit_copula`` and ``loads`` both call, so the ranks of a fit and of a
hand-edited file go through the same checks (FR-026).

``EmpiricalBetaMetalogCopula.condition`` gives an
``EmpiricalBetaConditionalMetalogCopula``: the same mixture over the rows, with
row weights given the conditions, cached with each variable's cumulative
weights along its rank lattice (research.md R7, R21).

Classes:
    EmpiricalBetaMetalogCopula: Metalog marginals joined by the empirical beta copula.
    EmpiricalBetaConditionalMetalogCopula: An empirical beta model conditioned on a scenario.
    _RowTile: One fixed-size tile of a model's padded rows (private).
    _ConditionLeaves: A scenario's cached leaves before the floor check (private).

Functions:
    _is_json_int: Whether a parsed JSON value is an integer, not a bool (private).
    _is_json_number: Whether a parsed JSON value is a number, not a bool (private).
    _check_saved_ranks_shape: Check saved ranks are num_rows rows of d numbers (private).
    _validate_ranks: Check that unpadded ranks are average ranks (private).
    _log_beta_norm: Each row's sum of betaln(R, n + 1 - R) over its columns (private).
    _fold_row_tiles: Fold a step over fixed-size tiles of a model's rows (private).
    _logsumexp_update: One step of an online logsumexp over row tiles (private).
    _beta_quantile_logits: One variable's beta quantiles as logits (private).
    _truncated_beta_quantile_logits: One variable's truncated beta quantiles as logits (private).
    _log_diff_exp: log(exp(big) - exp(small)) in log space (private).
    _equal_log_weights: Each row's log weight given the EQUAL conditions (private).
    _log_lattice_tails: Log beta tails at every rank-lattice point (private).
    _lattice_index: Each rank's rank-lattice index (private).
    _column_log_tails: One variable's log beta tails at given lattice indices (private).
    _log_beta_tails: Every row's log beta tails, one logit per variable (private).
    _log_mass_from_tails: A beta log mass on an interval, from its tails (private).
    _log_interval_masses: Each row's log beta mass on each interval (private).
    _log_weights_without_own_mass: Row log weights without a variable's own mass (private).
    _cumulative_lattice_weights: Cumulative row weights along each rank lattice (private).
    _condition_leaves: Compute a scenario's cached leaves (private).

See Also:
    metalog_jax.copula.base: MetalogCopula, the evaluators and the samplers.
    metalog_jax.copula._ranks: The average ranks and the row padding.
    metalog_jax.copula._lattice: The rank-lattice constants and beta CDF chains.

References:
    Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta copula.
    Journal of Multivariate Analysis, 155, 35-51.
    https://doi.org/10.1016/j.jmva.2016.11.010
"""

from collections.abc import Callable, Sequence
from typing import Any, Final, NamedTuple

import chex
import jax
import jax.numpy as jnp
from flax import struct
from jax import lax
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike

from metalog_jax.base.core import MetalogBase, _LogitScale
from metalog_jax.base.parameters import MetalogRandomVariableParameters
from metalog_jax.copula._lattice import (
    _half_integer_ends,
    _log_beta,
    beta_cdf_window,
    gather_ranks,
    lattice_log_norm,
)
from metalog_jax.copula._ranks import pad_rows, padded_row_count
from metalog_jax.copula._special import betaincinv
from metalog_jax.copula.base import (
    ConditionalMetalogCopula,
    MetalogCopula,
    _check_json_keys,
    _stream_uniforms,
    _validate_stream_ids,
)
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DependenceEstimator,
    _Blocks,
    _Floors,
)
from metalog_jax.utils import assert_condition

# The number of dimensions of the (n, d) ranks matrix
_RANKS_NDIM = 2

# The keys of the saved parameters block (contracts/json-format.md)
_PARAMETER_KEYS = ("num_rows", "ranks", "row_stream_id")

# An interval mass is a difference of lower tails while the upper end's lower
# tail is at most this, and of upper tails while the lower end's upper tail is
# (research.md R7): a tail no larger than 1/2 is the small side.
_SMALL_SIDE: Final = 0.5

_IMPROBABLE_INTERVALS = (
    "the INTERVAL conditions have log probability {} given the EQUAL "
    "conditions, below the limit {} (a probability of 1e-300)"
)


def _is_json_int(value: object) -> bool:
    """Return whether a parsed JSON value is an integer, not a bool.

    Args:
        value: The parsed value.

    Returns:
        bool: True if ``value`` is an int and not a bool.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def _is_json_number(value: object) -> bool:
    """Return whether a parsed JSON value is a number, not a bool.

    Args:
        value: The parsed value.

    Returns:
        bool: True if ``value`` is an int or a float and not a bool.
    """
    return isinstance(value, float) or _is_json_int(value)


def _check_saved_ranks_shape(ranks: object, num_rows: object, dim: int) -> None:
    """Check that saved ranks are ``num_rows`` lists of ``dim`` numbers.

    ``loads`` runs this before ``jnp.asarray``, so a ragged, short or long
    block raises a clear ``ValueError`` and never becomes an array of the
    wrong shape. The values themselves are checked later by ``from_ranks``.

    Args:
        ranks: The parsed ``ranks`` value of a saved file.
        num_rows: The parsed ``num_rows`` value of the same file.
        dim: The number of variables d, from the file's marginals.

    Raises:
        ValueError: If ``num_rows`` isn't a positive integer, or ``ranks``
            isn't a list of ``num_rows`` lists of ``dim`` numbers each.

    Example:
        >>> _check_saved_ranks_shape([[1.0, 2.0], [2.0, 1.0]], 2, 2)  # No error
        >>> _check_saved_ranks_shape([[1.0, 2.0], [2.0]], 2, 2)
        Traceback (most recent call last):
            ...
        ValueError: ranks must be num_rows = 2 rows of d = 2 numbers each
    """
    if not _is_json_int(num_rows) or num_rows < 1:
        raise ValueError(f"num_rows must be a positive integer, got {num_rows!r}")
    rows_ok = isinstance(ranks, list) and len(ranks) == num_rows
    if not rows_ok or not all(
        isinstance(row, list)
        and len(row) == dim
        and all(_is_json_number(value) for value in row)
        for row in ranks
    ):
        raise ValueError(
            f"ranks must be num_rows = {num_rows} rows of d = {dim} numbers each"
        )


def _validate_ranks(ranks: jax.Array) -> None:
    """Check that unpadded ranks are the average ranks of n rows of data.

    Each rank must be finite and a multiple of 1/2 from 1 to n, and each column
    must sum to n(n + 1)/2, as average ranks do. Ranks that are multiples of 1/2
    sum exactly in float64, so the column sums are compared exactly. The checks
    go through ``assert_condition``, so they raise ``ValueError`` on a direct
    call and surface as checkify errors under ``jax.jit`` or ``jax.vmap``.

    Args:
        ranks: The (n, d) float64 ranks, unpadded.

    Raises:
        ValueError: If a rank isn't finite, isn't a multiple of 1/2 from 1 to n,
            or a column doesn't sum to n(n + 1)/2, on a direct call.
        checkify.JaxRuntimeError: Under ``jax.vmap``, for the same values.

    Example:
        >>> import jax.numpy as jnp
        >>> _validate_ranks(jnp.array([[1.0, 1.5], [2.0, 1.5]]))  # No error
        >>> _validate_ranks(jnp.array([[1.0, 1.0], [2.0, 1.0]]))
        Traceback (most recent call last):
            ...
        ValueError: Each column of ranks must sum to n(n + 1)/2 = 3.0, got [3. 2.]
    """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
    num_rows = ranks.shape[0]
    doubled = 2.0 * ranks
    assert_condition(
        jnp.all(jnp.isfinite(ranks)),
        "ranks must be finite",
        error=ValueError,
    )
    on_lattice = (doubled == jnp.round(doubled)) & (ranks >= 1) & (ranks <= num_rows)
    assert_condition(
        jnp.all(on_lattice),
        "ranks must be multiples of 1/2 from 1 to n = {}",
        num_rows,
        error=ValueError,
    )
    expected = num_rows * (num_rows + 1) / 2
    sums = jnp.sum(ranks, axis=0)
    assert_condition(
        jnp.all(sums == expected),
        "Each column of ranks must sum to n(n + 1)/2 = {}, got {}",
        expected,
        sums,
        error=ValueError,
    )


def _log_beta_norm(
    ranks: jax.Array, mask: jax.Array, num_rows: chex.Numeric
) -> jax.Array:
    """Return each row's c_i = sum_j betaln(R_ij, n + 1 - R_ij), 0 on padded rows.

    The log beta functions come from the Stirling-corrected ``_log_beta``, never
    from a difference of ``lgamma`` values, so they keep their accuracy at ranks
    near 1e5 (research.md R21).

    Args:
        ranks: The (n_pad, d) padded ranks.
        mask: The (n_pad,) row mask, True on real rows.
        num_rows: The true row count n.

    Returns:
        jax.Array: The (n_pad,) float64 normalizers.

    Example:
        >>> import jax.numpy as jnp
        >>> ranks = jnp.array([[1.0, 2.0], [2.0, 1.0], [0.0, 0.0]])
        >>> norms = _log_beta_norm(ranks, jnp.array([True, True, False]), 2)
        >>> [round(float(c), 12) for c in norms]
        [-1.38629436112, -1.38629436112, 0.0]
    """
    n = jnp.asarray(num_rows, dtype=jnp.float64)
    real = mask[:, None]
    a = jnp.where(real, ranks, 1.0)
    b = jnp.where(real, n + 1.0 - ranks, 1.0)
    return jnp.where(mask, jnp.sum(_log_beta(a, b), axis=-1), 0.0)


class _RowTile(NamedTuple):
    """One fixed-size tile of an empirical beta model's padded rows.

    Attributes:
        ranks: The (tile, d) ranks of the tile's rows.
        log_beta_norm: The (tile,) normalizers c_i of the tile's rows.
        live: The (tile,) row mask: True on a real row that no earlier tile
            covered.
    """

    ranks: jax.Array
    log_beta_norm: jax.Array
    live: jax.Array


def _fold_row_tiles(
    model: "EmpiricalBetaMetalogCopula",
    step: Callable[[Any, _RowTile], Any],
    init: Any,
) -> Any:
    """Fold a step over fixed-size tiles of a model's padded rows, in order.

    A tile holds min(``_Blocks.ROW``, n_pad) rows, read from ``_Blocks.ROW`` when
    the call is traced. A ``lax.fori_loop`` slices tile k out of the model's
    arrays in place, so no temporary grows with n_pad (FR-015). Real rows come
    first, so the loop runs only the ceil(n / tile) tiles that hold one; its
    trip count is traced, so the loop is never unrolled, and its working memory
    is the same at every n_pad of at least one tile. When the tile size doesn't
    divide n_pad, the last tile ends at the last row, overlapping the one
    before, and its rows that the earlier tile covered are marked dead, so each
    real row is live in exactly one tile. The tiles run in a fixed order, so
    the fold's rounding doesn't depend on the batch. The traced trip count
    makes the fold a ``lax.while_loop``, which reverse-mode differentiation
    doesn't support.

    Args:
        model: The empirical beta model.
        step: Maps the carry and a ``_RowTile`` to the next carry.
        init: The initial carry.

    Returns:
        Any: The carry after the last tile.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> int(_fold_row_tiles(model, lambda total, rows: total + rows.live.sum(), 0))
        3
    """
    num_padded_rows = model.num_padded_rows
    tile = min(_Blocks.ROW.value, num_padded_rows)
    offsets = jnp.arange(tile)

    def run_tile(index: jax.Array, carry: Any) -> Any:
        first = index * tile
        start = jnp.minimum(first, num_padded_rows - tile)
        # With one tile the slices below are the whole arrays, so XLA would
        # hoist the step's work out of the loop and keep its results alive.
        # Tying the arrays to the loop index keeps the work in the loop, so the
        # memory is the same at every n_pad.
        (ranks, log_beta_norm, mask), _ = lax.optimization_barrier(
            ((model.ranks, model.log_beta_norm, model.mask), index)
        )
        rows = _RowTile(
            ranks=lax.dynamic_slice_in_dim(ranks, start, tile),
            log_beta_norm=lax.dynamic_slice_in_dim(log_beta_norm, start, tile),
            live=lax.dynamic_slice_in_dim(mask, start, tile)
            & (start + offsets >= first),
        )
        return step(carry, rows)

    # Only the tiles that hold a real row run, as real rows come first
    num_tiles = (model.num_rows + tile - 1) // tile
    return lax.fori_loop(0, num_tiles, run_tile, init)


def _logsumexp_update(
    carry: tuple[jax.Array, jax.Array], scores: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Fold one tile of scores into an online logsumexp over its last axis.

    The carry is the running maximum m and the running sum of exp(score - m).
    A tile whose scores are all -inf, such as a tile of padded rows, leaves the
    carry as it was: the shift is taken as 0 wherever the new maximum is -inf,
    so -inf - (-inf) never makes a NaN.

    Args:
        carry: The (T,) running maxima, -inf before any finite score, and the
            (T,) running scaled sums.
        scores: The (T, tile) scores, -inf on rows that don't count.

    Returns:
        tuple[jax.Array, jax.Array]: The updated maxima and scaled sums.

    Example:
        >>> import jax.numpy as jnp
        >>> init = (jnp.array([-jnp.inf]), jnp.array([0.0]))
        >>> carry = _logsumexp_update(init, jnp.array([[0.0, -jnp.inf]]))
        >>> carry = _logsumexp_update(carry, jnp.array([[-jnp.inf, -jnp.inf]]))
        >>> carry = _logsumexp_update(carry, jnp.array([[0.0, -jnp.inf]]))
        >>> float(carry[0][0] + jnp.log(carry[1][0])) == float(jnp.log(2.0))
        True
    """
    running_max, total = carry
    new_max = jnp.maximum(running_max, jnp.max(scores, axis=-1))
    shift = jnp.where(jnp.isfinite(new_max), new_max, 0.0)
    scaled = jnp.sum(jnp.exp(scores - shift[:, None]), axis=-1)
    return new_max, total * jnp.exp(running_max - shift) + scaled


def _beta_quantile_logits(
    column: tuple[jax.Array, jax.Array, jax.Array], num_rows: jax.Array
) -> jax.Array:
    """Return one variable's Beta(R, n + 1 - R) quantiles at p, as logits.

    The two-sided ``betaincinv`` gives x and 1 - x, each to full relative
    precision, so the logit log(x) - log(1 - x) keeps its precision in both
    tails. The caller passes p and q = 1 - p with whichever is smaller exact,
    as ``betaincinv`` asks: for a uniform u, q = 1 - u is exact where it is the
    smaller, as u is at least 1/2 there.

    Args:
        column: The variable's (size,) ranks R of the chosen rows, its (size,)
            probabilities p and their (size,) complements q.
        num_rows: The true row count n.

    Returns:
        jax.Array: The (size,) logits.

    Example:
        >>> import jax.numpy as jnp
        >>> # Beta(1, 2) has median 1 - 1/sqrt(2), whose logit is -asinh(1)
        >>> half = jnp.array([0.5, 0.5])
        >>> column = (jnp.array([1.0, 2.0]), half, half)
        >>> [round(float(t), 12) for t in _beta_quantile_logits(column, 2)]
        [-0.88137358702, 0.88137358702]
    """
    ranks, p, q = column
    x, one_minus_x = betaincinv(ranks, num_rows + 1.0 - ranks, p, q)
    return jnp.log(x) - jnp.log(one_minus_x)


def _truncated_beta_quantile_logits(
    model: "EmpiricalBetaMetalogCopula",
    column: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> jax.Array:
    """Return one variable's truncated beta quantiles at u, as logits.

    Row i's Beta(a, b), a = R_i and b = n + 1 - R_i, truncated to (lower,
    upper] has the quantile I^-1(I_lo + u (I_hi - I_lo)) (research.md R7).
    The target p = I_lo + u m and its complement q = S_hi + (1 - u) m, with
    the mass m = I_hi - I_lo and S = 1 - I, are each a sum of positive terms,
    formed in log space from the whole-lattice tails (``_column_log_tails``)
    and the small-side mass (``_log_mass_from_tails``), so whichever is
    smaller keeps its relative accuracy deep in either tail, and the
    two-sided ``betaincinv`` solves on that side. From -inf to +inf the mass
    is 1 and p is u: a ``FREE`` variable takes the same path.

    Args:
        model: The empirical beta model.
        column: The variable's (size,) ranks of the chosen rows, its (size,)
            uniforms, and its interval's lower and upper logits, scalars.

    Returns:
        jax.Array: The (size,) logits, before the clamp.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> # Beta(2, 1) above 1/2 has its median where x^2 = 5/8
        >>> column = (jnp.array([2.0]), jnp.array([0.5]), 0.0, jnp.inf)
        >>> x = jax.nn.sigmoid(_truncated_beta_quantile_logits(model, column))
        >>> [round(float(v), 12) for v in x ** 2]
        [0.625]
    """
    ranks, uniforms, lower_logit, upper_logit = column
    index = _lattice_index(model, ranks)
    log_below_lower, log_above_lower = _column_log_tails(model, lower_logit, index)
    log_below_upper, log_above_upper = _column_log_tails(model, upper_logit, index)
    log_mass = _log_mass_from_tails(
        (log_below_lower, log_above_lower), (log_below_upper, log_above_upper)
    )
    log_p = jnp.logaddexp(log_below_lower, jnp.log(uniforms) + log_mass)
    log_q = jnp.logaddexp(log_above_upper, jnp.log1p(-uniforms) + log_mass)
    n = model.num_rows.astype(jnp.float64)
    return _beta_quantile_logits((ranks, jnp.exp(log_p), jnp.exp(log_q)), n)


def _log_diff_exp(big: jax.Array, small: jax.Array) -> jax.Array:
    """Return log(exp(big) - exp(small)) for big >= small, in log space.

    Args:
        big: The larger log terms.
        small: The smaller log terms, of the same shape.

    Returns:
        jax.Array: The log differences: -inf where the terms are equal (or
        small is above big by rounding), and where both are -inf.

    Example:
        >>> import jax.numpy as jnp
        >>> big = jnp.log(jnp.array([0.5, 0.25, 0.0]))
        >>> small = jnp.log(jnp.array([0.25, 0.25, 0.0]))
        >>> [round(float(v), 12) for v in jnp.exp(_log_diff_exp(big, small))]
        [0.25, 0.0, 0.0]
    """
    finite = jnp.isfinite(big)
    shift = jnp.where(finite, big, 0.0)
    # A rounding that puts small above big gives -inf, not a NaN
    gap = jnp.where(finite, jnp.minimum(small - big, 0.0), -1.0)
    return jnp.where(finite, shift + jnp.log(-jnp.expm1(gap)), -jnp.inf)


def _equal_log_weights(
    model: "EmpiricalBetaMetalogCopula", equal: jax.Array, value_logit: jax.Array
) -> jax.Array:
    """Return each row's log weight given the ``EQUAL`` conditions alone.

    Row i's weight is 1/n times its beta densities at the ``EQUAL`` values:
    the density kernel's row score s_i (research.md R6) restricted to the
    ``EQUAL`` columns, (R_ij - 1) log u_j + (n - R_ij) log(1 - u_j) -
    betaln(R_ij, n + 1 - R_ij), with log u_j and log(1 - u_j) exact from the
    logit. The logits are capped at +-``_LogitScale.BOUND``, where an
    ``EQUAL`` value inside the support already lies (research.md R7), so every
    real row's weight is finite, however far in a tail the value is.

    Args:
        model: The empirical beta model.
        equal: The (d,) mask of ``EQUAL`` variables.
        value_logit: The (d,) logits of the ``EQUAL`` values; other entries are
            ignored.

    Returns:
        jax.Array: The (n_pad,) log weights, log(1/n) plus the ``EQUAL``
        terms; -inf on padded rows.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> # Beta(1, 2) and Beta(2, 1) have densities 1 and 1 at u = 1/2
        >>> weights = _equal_log_weights(
        ...     model, jnp.array([True, False]), jnp.zeros(2)
        ... )
        >>> [round(float(w), 12) for w in jnp.exp(weights[:3])]
        [0.5, 0.5, 0.0]
    """
    n = model.num_rows.astype(jnp.float64)
    real = model.mask[:, None]
    a = jnp.where(real, model.ranks, 1.0)
    b = jnp.where(real, n + 1.0 - model.ranks, 1.0)
    bound = _LogitScale.BOUND.value
    t = jnp.where(equal, jnp.clip(value_logit, -bound, bound), 0.0)
    terms = (
        (a - 1.0) * jax.nn.log_sigmoid(t)
        + (b - 1.0) * jax.nn.log_sigmoid(-t)
        - _log_beta(a, b)
    )
    row_terms = jnp.sum(jnp.where(equal, terms, 0.0), axis=-1)
    return jnp.where(model.mask, row_terms - jnp.log(n), -jnp.inf)


def _log_lattice_tails(
    t: jax.Array, num_rows: jax.Array, log_norm: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return log I_u and log(1 - I_u) at every point of the rank lattice.

    The chain of ``beta_cdf_window`` (research.md R21) summed in log space
    over the whole lattice rather than a window: on each of the two chains,
    log I_u at a point is the log of its own term, the terms above it and the
    chain's top end, and log(1 - I_u) the log of the terms strictly below it
    and the chain's bottom end. No term is dropped and nothing is subtracted,
    so each tail keeps its relative accuracy however small it is, even at
    ranks a window would read as exactly 0 or 1. The terms cost a few
    nanoseconds each, so the whole lattice costs about as much as one
    incomplete beta per row.

    Args:
        t: The query's logit, finite.
        num_rows: The true row count n.
        log_norm: The (2 n_pad,) constants from ``lattice_log_norm``.

    Returns:
        tuple[jax.Array, jax.Array]: The (2 n_pad,) log lower tails and log
        upper tails at the lattice points a = 1 + j/2; entries past a = n are
        padding.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._lattice import lattice_log_norm
        >>> log_lower, log_upper = _log_lattice_tails(
        ...     jnp.array(0.0), jnp.array(2), lattice_log_norm(2, 64)
        ... )
        >>> # Beta(1, 2) and Beta(2, 1) have 3/4 and 1/4 below 1/2
        >>> [round(float(v), 12) for v in jnp.exp(log_lower[jnp.array([0, 2])])]
        [0.75, 0.25]
        >>> [round(float(v), 12) for v in jnp.exp(log_upper[jnp.array([0, 2])])]
        [0.25, 0.75]
    """
    num_padded_rows = log_norm.shape[0] // 2
    n = jnp.asarray(num_rows, dtype=jnp.float64)
    log_u = jax.nn.log_sigmoid(t)
    log_v = jax.nn.log_sigmoid(-t)
    a = 1.0 + 0.5 * jnp.arange(2 * num_padded_rows, dtype=jnp.float64)
    exponent = a * log_u + (n - a) * log_v - log_norm
    # Column 0 holds the integer chain, column 1 the half-integer chain
    terms = jnp.where(a <= n, exponent, -jnp.inf).reshape(num_padded_rows, 2)
    above = lax.cumlogsumexp(terms, axis=0, reverse=True)
    below = jnp.concatenate(
        [jnp.full((1, 2), -jnp.inf), lax.cumlogsumexp(terms, axis=0)[:-1]]
    )
    half_top, half_bottom = _half_integer_ends(n, t)
    tops = jnp.stack([jnp.asarray(-jnp.inf), jnp.log(half_top)])
    bottoms = jnp.stack([n * log_v, jnp.log(half_bottom)])
    return (
        jnp.logaddexp(above, tops).reshape(-1),
        jnp.logaddexp(below, bottoms).reshape(-1),
    )


def _lattice_index(model: "EmpiricalBetaMetalogCopula", ranks: jax.Array) -> jax.Array:
    """Return the rank-lattice index 2 (R - 1) of each rank, inside the lattice.

    Args:
        model: The empirical beta model.
        ranks: Ranks R of any shape; padded rows' 0 maps to index 0.

    Returns:
        jax.Array: The int32 indices, of the shape of ``ranks``.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> _lattice_index(model, jnp.array([0.0, 1.0, 1.5, 2.0])).tolist()
        [0, 0, 1, 2]
    """
    num_lattice_points = model.lattice_log_norm.shape[0]
    index = jnp.round(2.0 * (ranks - 1.0)).astype(jnp.int32)
    return jnp.clip(index, 0, num_lattice_points - 1)


def _column_log_tails(
    model: "EmpiricalBetaMetalogCopula", t: jax.Array, index: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return one variable's log beta tails at one logit, at given lattice indices.

    The whole-lattice chain of ``_log_lattice_tails`` runs at t capped to
    +-``_LogitScale.BOUND``, and each index reads its pair log I_u(a,
    n + 1 - a) and log(1 - I_u). An infinite logit gives the exact ends, log
    (0, 1) at -inf and log (1, 0) at +inf.

    Args:
        model: The empirical beta model.
        t: The variable's logit, a scalar; NaN isn't allowed.
        index: The lattice indices to read, from ``_lattice_index``.

    Returns:
        tuple[jax.Array, jax.Array]: The log lower tails and log upper tails,
        of the shape of ``index``.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> # Beta(1, 2) has 3/4 below 1/2, and all of its mass below +inf
        >>> index = jnp.array([0, 2])
        >>> [round(float(v), 12) for v in jnp.exp(
        ...     _column_log_tails(model, jnp.array(0.0), index)[0])]
        [0.75, 0.25]
        >>> _column_log_tails(model, jnp.array(jnp.inf), index)[1].tolist()
        [-inf, -inf]
    """
    bound = _LogitScale.BOUND.value
    log_lower, log_upper = _log_lattice_tails(
        jnp.clip(t, -bound, bound), model.num_rows, model.lattice_log_norm
    )
    low, high = (t == -jnp.inf), (t == jnp.inf)
    log_lower = jnp.where(low, -jnp.inf, jnp.where(high, 0.0, log_lower[index]))
    log_upper = jnp.where(low, 0.0, jnp.where(high, -jnp.inf, log_upper[index]))
    return log_lower, log_upper


def _log_beta_tails(
    model: "EmpiricalBetaMetalogCopula", t: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return every row's log beta lower and upper tails, one logit per variable.

    Variable j's tails come from ``_column_log_tails`` at t_j, one variable
    at a time, and each row reads its pair log I_u(R_ij, n + 1 - R_ij) and
    log(1 - I_u) at its rank's lattice index 2 (R_ij - 1). An infinite logit
    gives the exact ends, log (0, 1) at -inf and log (1, 0) at +inf; the
    chain runs at the logit capped to +-``_LogitScale.BOUND``.

    Args:
        model: The empirical beta model.
        t: The (d,) logits; NaN isn't allowed.

    Returns:
        tuple[jax.Array, jax.Array]: The (n_pad, d) log lower tails and log
        upper tails. Padded rows hold the first lattice point's.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> log_lower, log_upper = _log_beta_tails(model, jnp.array([0.0, jnp.inf]))
        >>> # Beta(1, 2) has 3/4 below 1/2; at +inf every tail is exact
        >>> jnp.round(jnp.exp(log_lower[:2]), 12).tolist()
        [[0.75, 1.0], [0.25, 1.0]]
        >>> jnp.round(jnp.exp(log_upper[:2]), 12).tolist()
        [[0.25, 0.0], [0.75, 0.0]]
    """
    index = _lattice_index(model, model.ranks)
    log_lower, log_upper = lax.map(
        lambda column: _column_log_tails(model, *column), (t, index.T)
    )
    return log_lower.T, log_upper.T


def _log_mass_from_tails(
    lower_end: tuple[jax.Array, jax.Array], upper_end: tuple[jax.Array, jax.Array]
) -> jax.Array:
    """Return a beta distribution's log mass on (lower, upper], on the small side.

    The mass is the difference of the two lower tails while the upper end's
    lower tail is at most 1/2, the difference of the two upper tails while
    the lower end's upper tail is, and otherwise 1 minus both small tails
    (research.md R7). The differences are taken in log space, so a small
    mass in either tail keeps its relative accuracy.

    Args:
        lower_end: The log lower and log upper tails at the lower end.
        upper_end: The log lower and log upper tails at the upper end.

    Returns:
        jax.Array: The log masses, -inf where the interval holds none.

    Example:
        >>> import jax.numpy as jnp
        >>> lower_end = (jnp.log(jnp.array([0.25])), jnp.log(jnp.array([0.75])))
        >>> upper_end = (jnp.log(jnp.array([0.75])), jnp.log(jnp.array([0.25])))
        >>> [round(float(m), 12) for m in jnp.exp(
        ...     _log_mass_from_tails(lower_end, upper_end))]
        [0.5]
    """
    log_below_lower, log_above_lower = lower_end
    log_below_upper, log_above_upper = upper_end
    lower_tails = _log_diff_exp(log_below_upper, log_below_lower)
    upper_tails = _log_diff_exp(log_above_lower, log_above_upper)
    small_tails = jnp.exp(log_below_lower) + jnp.exp(log_above_upper)
    middle = jnp.log1p(-jnp.minimum(small_tails, 1.0))
    log_small_side = jnp.log(_SMALL_SIDE)
    return jnp.where(
        log_below_upper <= log_small_side,
        lower_tails,
        jnp.where(log_above_lower <= log_small_side, upper_tails, middle),
    )


def _log_interval_masses(
    model: "EmpiricalBetaMetalogCopula",
    interval: jax.Array,
    lower_logit: jax.Array,
    upper_logit: jax.Array,
) -> jax.Array:
    """Return each row's log beta mass on each ``INTERVAL`` variable's interval.

    The mass of Beta(R_ij, n + 1 - R_ij) on (sigmoid(lower), sigmoid(upper)]
    comes from one rank-lattice chain per bound (``_log_beta_tails``), on the
    side that keeps precision (research.md R7): the difference of the two
    lower tails while the upper end's lower tail is at most 1/2, the
    difference of the two upper tails while the lower end's upper tail is,
    and otherwise 1 minus both small tails. The differences are taken in log
    space, so a mass of 1e-12 in either tail keeps its relative accuracy, and
    so does every row's mass, however small. An interval from -inf to +inf
    has mass 1 in every row.

    Args:
        model: The empirical beta model.
        interval: The (d,) mask of ``INTERVAL`` variables.
        lower_logit: The (d,) logits of the lower ends.
        upper_logit: The (d,) logits of the upper ends.

    Returns:
        jax.Array: The (n_pad, d) log masses: 0 in the columns of other modes
        and on padded rows, and -inf where a row has no mass in the interval.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> masses = _log_interval_masses(
        ...     model,
        ...     jnp.array([True, False]),
        ...     jnp.array([0.0, 0.0]),
        ...     jnp.array([jnp.inf, 0.0]),
        ... )
        >>> # Beta(1, 2) and Beta(2, 1) put 1/4 and 3/4 above 1/2
        >>> [round(float(m), 12) for m in jnp.exp(masses[:2, 0])]
        [0.25, 0.75]
    """
    t = jnp.where(interval, jnp.stack([lower_logit, upper_logit]), 0.0)
    log_below_lower, log_above_lower = _log_beta_tails(model, t[0])
    log_below_upper, log_above_upper = _log_beta_tails(model, t[1])
    masses = _log_mass_from_tails(
        (log_below_lower, log_above_lower), (log_below_upper, log_above_upper)
    )
    return jnp.where(interval & model.mask[:, None], masses, 0.0)


def _log_weights_without_own_mass(
    log_equal_weights: jax.Array, log_masses: jax.Array
) -> jax.Array:
    """Return each row's log weight without each variable's own interval mass.

    Entry (i, k) is the ``EQUAL`` weight of row i plus the log masses of the
    ``INTERVAL`` variables other than k (research.md R7). A row with no mass
    in some other variable's interval stays at -inf; the -inf masses are
    counted, not subtracted, so no -inf - (-inf) makes a NaN.

    Args:
        log_equal_weights: The (n_pad,) ``EQUAL`` log weights.
        log_masses: The (n_pad, d) log interval masses, 0 off ``INTERVAL``.

    Returns:
        jax.Array: The (n_pad, d) log weights.

    Example:
        >>> import jax.numpy as jnp
        >>> masses = jnp.log(jnp.array([[0.5, 0.0, 1.0]]))
        >>> _log_weights_without_own_mass(jnp.zeros(1), masses).tolist()
        [[-inf, -0.6931471805599453, -inf]]
    """
    empty = log_masses == -jnp.inf
    finite = jnp.where(empty, 0.0, log_masses)
    others_empty = jnp.sum(empty, axis=-1, keepdims=True) - empty
    total = log_equal_weights[:, None] + jnp.sum(finite, axis=-1, keepdims=True)
    return jnp.where(others_empty > 0, -jnp.inf, total - finite)


def _cumulative_lattice_weights(
    model: "EmpiricalBetaMetalogCopula", log_weights: jax.Array
) -> jax.Array:
    """Return each variable's cumulative row weight along its rank lattice.

    Row i's weight for variable k, exp(``log_weights[i, k]``), goes to the
    lattice index 2 (R_ik - 1) of its rank, and the weights are summed along
    the lattice. Entry (k, j) is the total weight of the rows whose lattice
    index in column k is below j, so entry (k, 0) is 0, entry (k, 2 n_pad) is
    the column's total, and the weight at index j is entry j + 1 minus entry
    j (research.md R21).

    Args:
        model: The empirical beta model.
        log_weights: The (n_pad, d) log weights; -inf on padded rows.

    Returns:
        jax.Array: The (d, 2 n_pad + 1) cumulative weights.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> weights = jnp.log(jnp.array([[0.25, 0.25], [0.75, 0.75]]))
        >>> padded = jnp.full((64, 2), -jnp.inf).at[:2].set(weights)
        >>> _cumulative_lattice_weights(model, padded)[:, :4].tolist()
        [[0.0, 0.25, 0.25, 1.0], [0.0, 0.75, 0.75, 1.0]]
    """
    num_padded_rows, dim = model.ranks.shape
    real = model.mask[:, None]
    index = jnp.where(real, jnp.round(2.0 * (model.ranks - 1.0)), 0.0)
    weights = jnp.where(real, jnp.exp(log_weights), 0.0)
    columns = jnp.broadcast_to(jnp.arange(dim), index.shape)
    lattice = jnp.zeros((dim, 2 * num_padded_rows))
    lattice = lattice.at[columns, index.astype(jnp.int32)].add(weights)
    return jnp.concatenate([jnp.zeros((dim, 1)), jnp.cumsum(lattice, axis=-1)], axis=-1)


class _ConditionLeaves(NamedTuple):
    """The cached leaves of an empirical beta scenario, before the floor check.

    Attributes:
        log_weights: The (n_pad,) log row weights given every condition.
        log_normalizer: The logsumexp of ``log_weights``.
        log_interval_probability: log P of the ``INTERVAL`` conditions given
            the ``EQUAL`` ones; 0 with no ``INTERVAL`` variable.
        lattice_weights: The (d, 2 n_pad + 1) cumulative conditional weights.
    """

    log_weights: jax.Array
    log_normalizer: jax.Array
    log_interval_probability: jax.Array
    lattice_weights: jax.Array


def _condition_leaves(
    model: "EmpiricalBetaMetalogCopula",
    modes: jax.Array,
    lower_logit: jax.Array,
    upper_logit: jax.Array,
) -> _ConditionLeaves:
    """Compute an empirical beta scenario's cached leaves (research.md R7, R21).

    Row i's log weight is log(1/n), plus its beta log densities at the
    ``EQUAL`` values, plus its log masses on the ``INTERVAL`` intervals. log P
    is the logsumexp of these weights minus that of the ``EQUAL`` part alone.
    Variable k's lattice weights leave out k's own interval mass and are
    divided by the normalizer Z, so for an ``INTERVAL`` variable the weights
    times the rows' masses on k's interval sum to 1, and for the other modes
    the weights sum to 1. The modes enter only as masks, so every pattern of
    modes, all ``FREE`` and all ``EQUAL`` included, runs the same code.

    Args:
        model: The empirical beta model.
        modes: The (d,) integer ``ConditionMode`` values.
        lower_logit: The (d,) logits of the ``EQUAL`` values and the
            ``INTERVAL`` lower ends.
        upper_logit: The (d,) logits of the ``INTERVAL`` upper ends.

    Returns:
        _ConditionLeaves: The leaves.
    """
    interval = modes == ConditionMode.INTERVAL
    log_equal_weights = _equal_log_weights(
        model, modes == ConditionMode.EQUAL, lower_logit
    )
    log_masses = _log_interval_masses(model, interval, lower_logit, upper_logit)
    log_weights = log_equal_weights + jnp.sum(log_masses, axis=-1)
    log_normalizer = logsumexp(log_weights)
    log_probability = log_normalizer - logsumexp(log_equal_weights)
    log_without_own = _log_weights_without_own_mass(log_equal_weights, log_masses)
    return _ConditionLeaves(
        log_weights=log_weights,
        log_normalizer=log_normalizer,
        log_interval_probability=jnp.where(jnp.any(interval), log_probability, 0.0),
        lattice_weights=_cumulative_lattice_weights(
            model, log_without_own - log_normalizer
        ),
    )


@struct.dataclass
class EmpiricalBetaMetalogCopula(MetalogCopula):
    """Metalog marginals joined by the empirical beta copula.

    The copula is the mixture, with weight 1/n per row, of products of beta
    distributions: row i puts Beta(R_ij, n + 1 - R_ij) on variable j, where R_ij
    is the row's average rank in column j (Segers, Sibuya & Tsukahara 2017).
    Build a model with ``fit_copula`` or ``loads``, which both call
    ``from_ranks``; that constructor pads the ranks, builds the mask and the
    per-model constants, and checks the ranks (FR-026).

    With tied data the ranks are averages and can be halves, and the model is
    the average-rank empirical beta copula. Its density still integrates to 1
    and its CDF is still a valid CDF, but its margins are close to uniform, not
    exactly uniform. Exact uniform margins hold only for data without ties
    (research.md R6).

    The padded row count is static, so a new n in the same power-of-two band
    doesn't compile anew; the true row count is a traced leaf. Real rows come
    first and padded rows last, so a sampled row index below n is a real row.

    Attributes:
        num_padded_rows: The padded row count n_pad, a power of two at or above
            ``_RankPadding.MIN_ROWS``. Static.
        ranks: The (n_pad, d) float64 average ranks in [1, n]; padded rows are 0.
        mask: The (n_pad,) boolean row mask, True on the n real rows.
        num_rows: The true row count n, an int64 scalar.
        log_beta_norm: The (n_pad,) float64 c_i = sum_j betaln(R_ij,
            n + 1 - R_ij), which the density kernel subtracts; padded rows are 0.
        lattice_log_norm: The (2 n_pad,) float64 constants log a +
            betaln(a, n + 1 - a) at the lattice points a = 1 + j/2, for the CDF
            and sampling chains (research.md R21); entries past a = n are 0.
            Rebuilt at load, never saved.
        row_stream_id: The int64 stream ID of the sampling row choice,
            non-negative and equal to no variable ID.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> model.num_padded_rows, model.ranks.shape, int(model.mask.sum())
        (64, (64, 2), 3)

    See Also:
        metalog_jax.copula.base.MetalogCopula: The evaluators and samplers.

    References:
        Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
        copula. Journal of Multivariate Analysis, 155, 35-51.
        https://doi.org/10.1016/j.jmva.2016.11.010
    """

    num_padded_rows: int = struct.field(pytree_node=False)
    ranks: chex.Array
    mask: chex.Array
    num_rows: chex.Array
    log_beta_norm: chex.Array
    lattice_log_norm: chex.Array
    row_stream_id: chex.Array

    def __post_init__(self) -> None:
        """Check the static invariants, the family and the estimator.

        Raises:
            ValueError: If ``family`` isn't ``EMPIRICAL_BETA`` or ``estimator``
                isn't ``EMPIRICAL_RANKS``, or the base class's checks fail.
        """
        super().__post_init__()
        if self.family is not CopulaFamily.EMPIRICAL_BETA:
            raise ValueError(f"family must be EMPIRICAL_BETA, got {self.family!r}")
        if self.estimator is not DependenceEstimator.EMPIRICAL_RANKS:
            raise ValueError(
                f"estimator must be EMPIRICAL_RANKS, got {self.estimator!r}"
            )

    @classmethod
    def from_ranks(
        cls,
        *,
        ranks: ArrayLike,
        marginals: Sequence[MetalogBase],
        variable_ids: chex.Array | Sequence[int],
        row_stream_id: chex.Numeric,
    ) -> "EmpiricalBetaMetalogCopula":
        """Build a model from unpadded average ranks, after checking them.

        The ranks are padded to ``padded_row_count(n)`` rows, real rows first,
        and the mask, ``log_beta_norm`` and ``lattice_log_norm`` are computed
        from them. n, d and the padded row count come from the static shape of
        ``ranks``, so the constructor works under ``jax.jit``, ``jax.vmap`` and
        ``jax.eval_shape``. The value checks go through ``assert_condition``:
        the ranks must be finite multiples of 1/2 from 1 to n with each column
        summing to n(n + 1)/2, and the stream IDs must pass
        ``_validate_stream_ids``.

        Args:
            ranks: The (n, d) average ranks of the data, unpadded.
            marginals: The d fitted metalog marginals, in column order.
            variable_ids: The d distinct non-negative stream IDs.
            row_stream_id: The non-negative stream ID of the row choice, equal
                to no variable ID.

        Returns:
            EmpiricalBetaMetalogCopula: The model.

        Raises:
            ValueError: If ``ranks`` isn't two-dimensional, the static sizes
                disagree, or (on a direct call) a rank or stream ID check fails.
            checkify.JaxRuntimeError: Under ``jax.vmap``, if a value check fails.
        """  # noqa: DOC503 -- assert_condition raises the checkify error
        ranks = jnp.asarray(ranks, dtype=jnp.float64)
        if ranks.ndim != _RANKS_NDIM:
            raise ValueError(f"ranks must be an (n, d) matrix, got shape {ranks.shape}")
        num_rows, dim = ranks.shape
        _validate_ranks(ranks)
        _validate_stream_ids(variable_ids, row_stream_id)
        num_padded_rows = padded_row_count(num_rows)
        padded, mask = pad_rows(ranks, num_padded_rows)
        n = jnp.asarray(num_rows, dtype=jnp.int64)
        return cls(
            marginals=tuple(marginals),
            dim=dim,
            family=CopulaFamily.EMPIRICAL_BETA,
            estimator=DependenceEstimator.EMPIRICAL_RANKS,
            variable_ids=jnp.asarray(variable_ids, dtype=jnp.int64),
            num_padded_rows=num_padded_rows,
            ranks=padded,
            mask=mask,
            num_rows=n,
            log_beta_norm=_log_beta_norm(padded, mask, n),
            lattice_log_norm=lattice_log_norm(n, num_padded_rows),
            row_stream_id=jnp.asarray(row_stream_id, dtype=jnp.int64),
        )

    def _parameters_json(self) -> dict:
        """Return the ``EMPIRICAL_BETA`` parameters block, as JSON-ready values.

        The block holds the true row count, the n unpadded rows of ranks in the
        data's row order, and the row stream ID (contracts/json-format.md).
        Ranks don't reveal the data's values, so no data value is saved. The
        padded row count, the mask, ``log_beta_norm`` and ``lattice_log_norm``
        all follow from the ranks and the current row padding, so they're
        rebuilt at load rather than saved, and a later change to the padding
        never breaks a file (FR-028).

        Returns:
            dict: ``num_rows`` and ``row_stream_id`` as ints, and ``ranks`` as
            n lists of d floats.
        """
        num_rows = int(self.num_rows)
        return {
            "num_rows": num_rows,
            "ranks": self.ranks[:num_rows].tolist(),
            "row_stream_id": int(self.row_stream_id),
        }

    @classmethod
    def _from_parameters_json(
        cls,
        parameters: dict,
        *,
        marginals: tuple[MetalogBase, ...],
        variable_ids: jax.Array,
    ) -> "EmpiricalBetaMetalogCopula":
        """Check a saved ``EMPIRICAL_BETA`` parameters block and build the model.

        The block must hold exactly ``num_rows``, ``ranks`` and
        ``row_stream_id``, and ``ranks`` must be ``num_rows`` rows of d
        numbers. The model is then built through ``from_ranks``, as a fit is,
        which checks the ranks' values and the row stream ID again and rebuilds
        the padding, the mask and the per-model constants (FR-026, FR-028).

        Args:
            parameters: The file's ``parameters`` object, a dict whose keys are
                unchecked.
            marginals: The d marginals, rebuilt and re-certified.
            variable_ids: The (d,) int64 IDs, already checked to be distinct
                and non-negative.

        Returns:
            EmpiricalBetaMetalogCopula: The model.

        Raises:
            ValueError: If the block's keys are wrong, ``num_rows`` isn't a
                positive integer, ``ranks`` has the wrong shape, or a rank or
                the row stream ID fails ``from_ranks``'s checks.
        """  # noqa: DOC502 -- the helpers and from_ranks raise these
        parameters = _check_json_keys("parameters", parameters, _PARAMETER_KEYS)
        _check_saved_ranks_shape(
            parameters["ranks"], parameters["num_rows"], len(marginals)
        )
        return cls.from_ranks(
            ranks=jnp.asarray(parameters["ranks"], dtype=jnp.float64),
            marginals=marginals,
            variable_ids=variable_ids,
            row_stream_id=parameters["row_stream_id"],
        )

    def _copula_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the empirical beta copula log density at sigmoid(t), one tile.

        Row i's log density is s_i = [L | L'] [R_i - 1 | n - R_i]^T - c_i,
        where L = log_sigmoid(t) and L' = log_sigmoid(-t) are log u and
        log(1 - u), exact in both tails, and c_i is ``log_beta_norm``. The
        copula log density is the logsumexp over rows of s_i - log n, with
        padded rows at -inf (Segers, Sibuya & Tsukahara 2017, eq. 2.4;
        research.md R6). The rows run through ``_fold_row_tiles`` with an
        online logsumexp, so working memory is O(T x ``_Blocks.ROW``), whatever
        n_pad. Each point's result depends only on its own logits.

        Args:
            t: The (T, d) finite logits of the uniforms.

        Returns:
            jax.Array: The (T,) copula log densities.

        References:
            Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
            copula. Journal of Multivariate Analysis, 155, 35-51, eq. (2.4).
            https://doi.org/10.1016/j.jmva.2016.11.010
        """
        logs = jnp.concatenate([jax.nn.log_sigmoid(t), jax.nn.log_sigmoid(-t)], axis=-1)
        n = self.num_rows.astype(jnp.float64)
        log_weight = -jnp.log(n)

        def step(
            carry: tuple[jax.Array, jax.Array], rows: _RowTile
        ) -> tuple[jax.Array, jax.Array]:
            exponents = jnp.concatenate([rows.ranks - 1.0, n - rows.ranks], axis=-1)
            scores = logs @ exponents.T + (log_weight - rows.log_beta_norm)
            return _logsumexp_update(carry, jnp.where(rows.live, scores, -jnp.inf))

        num_points = t.shape[0]
        init = (jnp.full(num_points, -jnp.inf), jnp.zeros(num_points))
        running_max, total = _fold_row_tiles(self, step, init)
        return running_max + jnp.log(total)

    def _copula_cdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the empirical beta copula CDF at sigmoid(t), one tile.

        The copula CDF is the mean over rows of the product, over the d
        variables, of I_u(R_ij, n + 1 - R_ij), the CDF of Beta(R_ij,
        n + 1 - R_ij) at u_j (Segers, Sibuya & Tsukahara 2017, eq. 2.2;
        research.md R6). Each query point and variable gets one rank-lattice
        window, ``beta_cdf_window``, so the tile holds T x d windows of
        WINDOW x sqrt(n_pad) points (research.md R21). The rows then run
        through ``_fold_row_tiles``: each row gathers its d factors from the
        windows by rank, multiplies them and adds the product, if the row is
        live, to a running sum, which is divided by n at the end. The factors
        are I_u itself, a sum of positive chain terms, so each keeps its
        relative accuracy. Working memory is O(T x d x (``_Blocks.ROW`` +
        WINDOW x sqrt(n_pad))), whatever the number of query points. Each
        point's result depends only on its own logits.

        Args:
            t: The (T, d) logits of the uniforms, capped to
                [-_LogitScale.BOUND, _LogitScale.BOUND].

        Returns:
            jax.Array: The (T,) copula CDF values.

        References:
            Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
            copula. Journal of Multivariate Analysis, 155, 35-51, eq. (2.2).
            https://doi.org/10.1016/j.jmva.2016.11.010
        """
        num_points, dim = t.shape
        flat_windows = jax.vmap(beta_cdf_window, in_axes=(0, None, None))(
            t.reshape(-1), self.num_rows, self.lattice_log_norm
        )
        windows = jax.tree.map(
            lambda leaf: leaf.reshape(num_points, dim, *leaf.shape[1:]),
            flat_windows,
        )
        # Maps a query's d windows and the (tile, d) ranks to the (d, tile) I_u
        gather_column = jax.vmap(gather_ranks, in_axes=(0, 1))

        def step(total: jax.Array, rows: _RowTile) -> jax.Array:
            def row_sum(query_windows: Any) -> jax.Array:
                factors, _ = gather_column(query_windows, rows.ranks)
                products = jnp.prod(factors, axis=0)
                return jnp.sum(jnp.where(rows.live, products, 0.0))

            return total + jax.vmap(row_sum)(windows)

        total = _fold_row_tiles(self, step, jnp.zeros(num_points))
        return total / self.num_rows.astype(jnp.float64)

    def _copula_sample_logits(
        self, rv_params: MetalogRandomVariableParameters
    ) -> jax.Array:
        """Return the logits of ``rv_params.size`` empirical beta copula samples.

        Each sample picks row i = min(floor(u_row n), n - 1) with u_row from
        the stream of ``row_stream_id``; real rows come first, so the row is a
        real one. Variable j's value is then the Beta(R_ij, n + 1 - R_ij)
        quantile at u_j, from variable j's own stream, which samples the
        mixture of Segers, Sibuya & Tsukahara (2017), eq. (2.3), by inverse
        transform (research.md R6, R14). The quantile comes from the two-sided
        ``betaincinv`` as the pair (x, 1 - x), and the logit is
        log(x) - log(1 - x); ``rvs`` and ``copula_rvs`` clamp it (FR-019).

        Variable j's sample depends only on the row choice, its own rank, its
        own uniform and, in ``rvs``, its own marginal: nothing sums over the
        variables. The columns go through ``lax.map`` one at a time, so each
        column's arithmetic runs in the same compiled kernel on the same
        shapes whatever d is and wherever the column sits. So, for one seed
        and one backend, reordering the variables (same data, IDs and row
        stream ID) permutes the samples' columns bit for bit, and adding a
        variable with ``row_stream_id`` given leaves the other columns bit for
        bit the same (FR-018). Adding a variable without it can move the
        default row stream ID, and so every row choice. The guarantee covers
        the joint model's sampling, not a conditioned scenario's, whose row
        weights are summed in column order.

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the copula samples.

        Raises:
            NotImplementedError: If ``rv_params.prng_params`` is
                ``HDRPRNGParameters``.
            chex.AssertionError: If ``size`` isn't positive or exceeds
                ``max_draws``.

        References:
            Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
            copula. Journal of Multivariate Analysis, 155, 35-51, eq. (2.3).
            https://doi.org/10.1016/j.jmva.2016.11.010
        """  # noqa: DOC502 -- _stream_uniforms raises these
        uniforms = _stream_uniforms(
            rv_params.prng_params,
            jnp.append(self.variable_ids, self.row_stream_id),
            rv_params.size,
            max_draws=rv_params.max_draws,
        )
        n = self.num_rows.astype(jnp.float64)
        rows = jnp.minimum(jnp.floor(uniforms[:, -1] * n), n - 1.0).astype(jnp.int64)
        u = uniforms[:, :-1].T
        columns = (self.ranks[rows].T, u, 1.0 - u)
        logits = lax.map(lambda column: _beta_quantile_logits(column, n), columns)
        return logits.T

    def _condition_single(
        self, modes: jax.Array, lower: jax.Array, upper: jax.Array
    ) -> "EmpiricalBetaConditionalMetalogCopula":
        """Build the scenario of one condition, after the family's floor check.

        ``condition`` has checked the arrays' shapes and the rules every family
        shares. The bounds become copula-scale logits through each marginal's
        CDF logit, so a partly overlapping interval gets the logits of its
        clipped version, and the cached leaves follow from them
        (``_condition_leaves``). If any mode is ``INTERVAL``, the probability
        of all the intervals together, given the ``EQUAL`` conditions, must be
        at least 1e-300 (``_Floors.LOG_INTERVAL_PROBABILITY``, FR-025); a
        condition with ``EQUAL`` and ``FREE`` modes alone is never rejected
        here, however far in a tail its values are. The modes enter only as
        masks, so the hook runs under ``jax.jit``, ``jax.vmap`` and
        ``jax.eval_shape`` with the modes traced.

        Args:
            modes: The (d,) integer ``ConditionMode`` values.
            lower: The (d,) float64 ``EQUAL`` values and ``INTERVAL`` lower
                ends, as given.
            upper: The (d,) float64 ``INTERVAL`` upper ends, as given.

        Returns:
            EmpiricalBetaConditionalMetalogCopula: The scenario, with
            ``parent=self`` and the three arrays as given.

        Raises:
            ValueError: On a direct call, if the intervals' probability is
                below 1e-300.
            checkify.JaxRuntimeError: Under ``jax.vmap``, for the same values.
        """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
        logits = self._marginal_logits(jnp.stack([lower, upper]))
        leaves = _condition_leaves(self, modes, logits[0], logits[1])
        floor = _Floors.LOG_INTERVAL_PROBABILITY.value
        assert_condition(
            ~jnp.any(modes == ConditionMode.INTERVAL)
            | (leaves.log_interval_probability >= floor),
            _IMPROBABLE_INTERVALS,
            leaves.log_interval_probability,
            floor,
            error=ValueError,
        )
        return EmpiricalBetaConditionalMetalogCopula(
            parent=self,
            modes=modes,
            lower=lower,
            upper=upper,
            lower_logit=logits[0],
            upper_logit=logits[1],
            **leaves._asdict(),
        )


@struct.dataclass
class EmpiricalBetaConditionalMetalogCopula(ConditionalMetalogCopula):
    """An empirical beta model conditioned on a scenario.

    Built by ``EmpiricalBetaMetalogCopula.condition``, never directly. Given
    the conditions, the copula is still a mixture over the data's rows, with
    new row weights: row i's weight is 1/n times its beta densities at the
    ``EQUAL`` values times its beta masses on the ``INTERVAL`` intervals, and
    each non-``EQUAL`` variable keeps row i's Beta(R_ij, n + 1 - R_ij),
    truncated to its interval if it has one (research.md R7). Every result is
    a closed form over these weights, with no sampling or approximation error
    beyond floating point and a solver's stated residual (FR-023).

    The cached leaves are computed once, by ``condition``, and never saved;
    loading a saved scenario computes them again. The interval masses come
    from rank-lattice chains on the small side of each bound, given as logits
    (research.md R20, R21), so they keep their relative accuracy deep in
    either tail.

    Accuracy (FR-023): while the probability of the ``INTERVAL`` conditions,
    given the ``EQUAL`` ones, is at least 1e-12, conditional quantiles at p
    from 0.001 to 0.999 are within a relative 1e-8, and conditional CDFs
    within 1e-10. Outside that range of p a quantile is still finite, inside
    its interval and non-decreasing in p, kept inside the safe range of FR-019
    (widened to take in its interval), with best-effort accuracy. Below 1e-12,
    down to the 1e-300 limit, results stay valid (samples inside their
    intervals, finite densities, CDFs in [0, 1] and non-decreasing) and
    accuracy is best-effort. A condition below 1e-300 is rejected.

    Attributes:
        log_weights: The (n_pad,) log row weights given every condition:
            log(1/n), plus the log beta densities at the ``EQUAL`` values,
            plus the log masses on the ``INTERVAL`` intervals. Padded rows are
            -inf. With every mode ``FREE`` it is log(1/n) on the real rows.
        log_normalizer: log Z, the logsumexp of ``log_weights``.
        log_interval_probability: log P of all ``INTERVAL`` conditions
            together, given the ``EQUAL`` conditions; exactly 0 when no mode
            is ``INTERVAL``.
        lower_logit: The (d,) copula-scale logits of ``lower``: -inf at or
            below the support. Read for the ``INTERVAL`` lower ends and the
            ``EQUAL`` values.
        upper_logit: The (d,) copula-scale logits of ``upper``: +inf at or
            above the support. Read for the ``INTERVAL`` upper ends.
        lattice_weights: The (d, 2 n_pad + 1) cumulative conditional weights
            along each variable's rank lattice. Variable k's row weight is
            exp(``log_weights`` - log Z) without k's own interval mass, at
            lattice index 2 (R_ik - 1); entry (k, j) sums the weights of the
            rows below index j, so entry (k, 0) is 0. The weights times the
            rows' masses on k's interval sum to 1 for an ``INTERVAL``
            variable, and the weights themselves sum to 1 otherwise. About
            42 MB at n_pad = 131,072 and d = 20 (research.md R21).

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.copula.enums import ConditionMode
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = EmpiricalBetaMetalogCopula.from_ranks(
        ...     ranks=jnp.array([[1.0, 2.0], [2.0, 1.0]]),
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ...     row_stream_id=206,
        ... )
        >>> scenario = model.condition(
        ...     [ConditionMode.INTERVAL, ConditionMode.FREE],
        ...     [0.0, 0.0],
        ...     [jnp.inf, 0.0],
        ... )
        >>> # Half of the copula's mass lies above the median of variable 0
        >>> round(float(jnp.exp(scenario.log_interval_probability)), 12)
        0.5
        >>> scenario.lattice_weights.shape
        (2, 129)

    See Also:
        metalog_jax.copula.base.ConditionalMetalogCopula: The evaluators.

    References:
        Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
        copula. Journal of Multivariate Analysis, 155, 35-51.
        https://doi.org/10.1016/j.jmva.2016.11.010
    """

    log_weights: chex.Array
    log_normalizer: chex.Array
    log_interval_probability: chex.Array
    lower_logit: chex.Array
    upper_logit: chex.Array
    lattice_weights: chex.Array

    def _interval_logits(self) -> tuple[jax.Array, jax.Array]:
        """Return the cached logits of the conditions' ends.

        They are the base class's logits, computed once by ``condition``.

        Returns:
            tuple[jax.Array, jax.Array]: The (d,) lower and upper logits.
        """
        return self.lower_logit, self.upper_logit

    def _conditional_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the conditional copula log density of one tile of logits.

        The density of the non-``EQUAL`` uniforms given the conditions is
        sum_i w_i^EQ prod_(non-EQUAL j) f_ij(u_j) / Z (research.md R7), with
        w_i^EQ row i's weight given the ``EQUAL`` values, f_ij the density
        of Beta(R_ij, n + 1 - R_ij), and Z = exp(``log_normalizer``). The
        numerator is the model's copula density with the ``EQUAL`` columns
        set to their values' logits, capped to +-``_LogitScale.BOUND`` as
        the weights' are, so it runs through the model's own kernel: the
        query tile of ``_Blocks.QUERY`` points against row tiles of
        ``_Blocks.ROW`` rows with an online logsumexp, whose working memory
        grows with neither the query count nor n (FR-015). Every pattern of
        modes runs the same code: with every mode ``FREE``, Z is 1 and the
        result is the model's copula log density; with every mode ``EQUAL``,
        the numerator is Z, and the density of no variables is exactly 1, so
        the mask of non-``EQUAL`` variables, empty there, sets the result to
        exactly 0 rather than log Z - log Z's rounding. The base class masks
        the points outside the intervals and supports.

        Args:
            t: The (T, d) finite logits; the ``EQUAL`` columns are ignored.

        Returns:
            jax.Array: The (T,) conditional copula log densities.
        """
        bound = _LogitScale.BOUND.value
        equal = self.modes == ConditionMode.EQUAL
        values = jnp.clip(jnp.where(equal, self.lower_logit, 0.0), -bound, bound)
        full = jnp.where(equal, values, t)
        log_density = self.parent._copula_logpdf_logits(full) - self.log_normalizer
        return jnp.where(jnp.any(~equal), log_density, 0.0)

    def _conditional_sample_logits(
        self, rv_params: MetalogRandomVariableParameters
    ) -> jax.Array:
        """Return the copula-scale logits of ``rv_params.size`` samples.

        Each sample picks the first row whose cumulative normalized weight
        exceeds u_row, the row stream's uniform, capped at n - 1: a
        categorical draw over the rows given the conditions. Each
        non-``EQUAL`` variable k then takes its chosen row's beta quantile at
        u_k, the uniform of its own ID's stream: truncated to its interval
        for ``INTERVAL`` (``_truncated_beta_quantile_logits``), and plain for
        ``FREE``, whose interval is the whole line (research.md R7, R14). The
        modes are traced, so every variable's stream is read and an
        ``EQUAL`` variable's uniform is left unused: its column depends on
        nothing it draws, and ``rvs`` replaces it by the value, so its ID
        moves no sample (FR-021). The columns go through ``lax.map`` one at
        a time, as the model's sampler does. ``rvs`` clamps each column as
        ``_conditional_clamp`` says.

        Only the uniform streams, not the samples, are guaranteed under a
        reordering of the variables (research.md R14): the row weights sum
        terms over the variables in column order, so a reordering can move a
        weight by a rounding error, and with it, rarely, a row choice.

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the samples.

        Raises:
            NotImplementedError: If ``rv_params.prng_params`` is
                ``HDRPRNGParameters``.
            chex.AssertionError: If ``size`` isn't positive or exceeds
                ``max_draws``.
        """  # noqa: DOC502 -- _stream_uniforms raises these
        parent = self.parent
        uniforms = _stream_uniforms(
            rv_params.prng_params,
            jnp.append(parent.variable_ids, parent.row_stream_id),
            rv_params.size,
            max_draws=rv_params.max_draws,
        )
        cumulative = jnp.cumsum(jnp.exp(self.log_weights - self.log_normalizer))
        chosen = jnp.searchsorted(cumulative, uniforms[:, -1], side="right")
        rows = jnp.minimum(chosen, parent.num_rows - 1)
        interval = self.modes == ConditionMode.INTERVAL
        columns = (
            parent.ranks[rows].T,
            uniforms[:, :-1].T,
            jnp.where(interval, self.lower_logit, -jnp.inf),
            jnp.where(interval, self.upper_logit, jnp.inf),
        )
        logits = lax.map(
            lambda column: _truncated_beta_quantile_logits(parent, column), columns
        )
        return logits.T
