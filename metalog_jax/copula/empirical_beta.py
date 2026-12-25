# Copyright: Travis Jefferies 2026
"""The empirical beta copula joined to metalog marginals.

The empirical beta copula (Segers, Sibuya & Tsukahara 2017) smooths the
empirical copula of n rows of data: row i contributes the product, over the d
variables, of Beta(R_ij, n + 1 - R_ij) distributions, where R_ij is the row's
rank in column j. The model keeps the data's average ranks, padded to a
power-of-two row count so every n in one band shares a compiled shape, and two
per-model constants that the kernels read: each row's sum of log beta functions
and the rank lattice's constants.

Every model is built through one constructor: ``loads`` calls
``EmpiricalBetaMetalogCopula.from_ranks`` with unpadded ranks, which pads them
for ``_from_padded_ranks``, and ``fit_copula`` hands that one its padded ranks.
So the ranks of a fit and of a hand-edited file go through the same checks.

``EmpiricalBetaMetalogCopula.condition`` gives an
``EmpiricalBetaConditionalMetalogCopula``: the same mixture over the rows, with
row weights given the conditions, cached with each variable's cumulative
weights along its rank lattice.

Sampling picks a row with the uniform stream of ``row_stream_id``, then takes
variable j's beta quantile of that row at a uniform from the stream of
``variable_ids[j]``. The streams are jax.random's or the HDR generator's, by
the type of ``rv_params.prng_params``, and every one of them comes from
``_stream_uniforms``.

Classes:
    EmpiricalBetaMetalogCopula: Metalog marginals joined by the empirical beta copula.
    EmpiricalBetaConditionalMetalogCopula: An empirical beta model conditioned on a scenario.
    _RowTile: One fixed-size tile of a model's padded rows (private).
    _ConditionLeaves: A scenario's cached leaves before the floor check (private).
    _LatticeSums: Weighted sums over one variable's rank lattice at one logit (private).
    _WeightedWindow: A rank-lattice window with a variable's weights on it (private).
    _EndWindow: An interval end's weighted window and sums (private).
    _Bracket: A bracket around each quantile, with its residuals (private).

Functions:
    _check_saved_ranks_shape: Check saved ranks are num_rows rows of d numbers (private).
    _validate_ranks: Check that padded ranks are average ranks (private).
    _log_beta_norm: Each row's sum of betaln(R, n + 1 - R) over its columns (private).
    _fold_row_tiles: Fold a step over fixed-size tiles of a model's rows (private).
    _logsumexp_update: One step of an online logsumexp over row tiles (private).
    _beta_quantile_logits: One variable's beta quantiles as logits (private).
    _truncated_beta_quantile_logits: One variable's truncated beta quantiles as logits (private).
    _log_diff_exp: log(exp(big) - exp(small)) in log space (private).
    _equal_log_weights: Each row's log weight given the EQUAL conditions (private).
    _lattice_chain: The log terms and ends that make up the beta tails (private).
    _chain_tails: The log beta tails from a chain's log terms and ends (private).
    _log_lattice_tails: Log beta tails at every rank-lattice point (private).
    _lattice_index: Each rank's rank-lattice index (private).
    _column_log_tails: One variable's log beta tails at given lattice indices (private).
    _log_beta_tails: Every row's log beta tails, one logit per variable (private).
    _log_mass_from_tails: A beta log mass on an interval, from its tails (private).
    _log_interval_masses: Each row's log beta mass on each interval (private).
    _log_weights_without_own_mass: Row log weights without a variable's own mass (private).
    _cumulative_lattice_weights: Cumulative row weights along each rank lattice (private).
    _condition_leaves: Compute a scenario's cached leaves (private).
    _window_weights: A variable's weights on a window, below and above it (private).
    _weighted_window: A rank-lattice window with a variable's weights on it (private).
    _lattice_sums: One variable's weighted lattice sums at one logit (private).
    _end_window: An interval end's weighted window and sums, exact at +-inf (private).
    _column_ends: One variable's weighted windows at its interval's ends (private).
    _conditional_tails: G_k, 1 - G_k and their derivatives from the lattice sums (private).
    _uniform_tails: The uniform law's CDF pair on an interval, a fallback (private).
    _column_tails: One variable's conditional CDF pair at a tile of logits (private).
    _end_tails: An interval end's beta tails at given lattice indices (private).
    _weight_above_end: The weight below a lattice index lying above an end (private).
    _component_quantile_logits: One lattice point's truncated beta quantiles (private).
    _quantile_start_logits: A start for the quantile from the lattice weights (private).
    _quantile_steps: The small-side residual of G_k(t) = p and two steps (private).
    _first_inside: The first candidate step inside a bracket (private).
    _narrow: Move a bracket's end to an iterate, by the Illinois rule (private).
    _false_position: The false-position point of a bracket (private).
    _newton_quantile_logits: The bracketed Newton solve of G_k(t) = p (private).
    _lattice_log_coefficients: Each variable's log mixture coefficients (private).
    _column_log_densities: One variable's beta mixture log density at a tile (private).
    _conditional_marginal_log_densities: Each variable's conditional log density (private).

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
from jax.custom_derivatives import SymbolicZero
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike

from metalog_jax.base._saved_files import (
    _check_json_keys,
    _is_number,
    _is_whole,
    _saved_reals,
    _saved_whole,
)
from metalog_jax.base.core import MetalogBase, _LogitScale
from metalog_jax.base.parameters import MetalogRandomVariableParameters
from metalog_jax.copula._lattice import (
    LatticeWindow,
    _half_integer_ends,
    _log_beta,
    beta_cdf_window,
    beta_window_chain,
    gather_ranks,
    lattice_log_norm,
)
from metalog_jax.copula._ranks import pad_rows, padded_row_count
from metalog_jax.copula._special import betaincinv
from metalog_jax.copula.base import (
    ConditionalMetalogCopula,
    MetalogCopula,
    _copula_log_density_kernel,
    _differentiable_kernel,
    _map_query_tiles,
    _stream_uniforms,
    _validate_stream_ids,
)
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DependenceEstimator,
    _Blocks,
    _ConditionalPpf,
    _Floors,
    _UniformClamp,
)
from metalog_jax.utils import assert_condition

# The number of dimensions of the (n, d) ranks matrix
_RANKS_NDIM = 2

# The keys of the saved parameters block
_PARAMETER_KEYS = ("num_rows", "ranks", "row_stream_id")

# An interval mass is a difference of lower tails while the upper end's lower
# tail is at most this, and of upper tails while the lower end's upper tail is
# at most this: a tail no larger than 1/2 is the small side, where a difference
# keeps its relative accuracy.
_SMALL_SIDE: Final = 0.5

# The lowest finite log, a stand-in for log 0 where a log sum is differentiated:
# the derivative of a sum of -infs is infinity minus infinity, NaN. It is too
# low to change a sum that has any other term.
_LOWEST_LOG: Final = float(jnp.finfo(jnp.float64).min)

_IMPROBABLE_INTERVALS = (
    "the INTERVAL conditions have log probability {} given the EQUAL "
    "conditions, below the limit {} (a probability of 1e-300)"
)


def _is_row_of_numbers(row: object, dim: int) -> bool:
    """Tell whether a saved row of ranks is a list of ``dim`` JSON numbers.

    Args:
        row: One parsed row of a saved ``ranks`` block.
        dim: The number of variables d, from the file's marginals.

    Returns:
        bool: True if ``row`` is a list of ``dim`` numbers, none a boolean.
    """
    return (
        isinstance(row, list)
        and len(row) == dim
        and all(_is_number(value) for value in row)
    )


def _check_saved_ranks_shape(
    ranks: object, num_rows: object, dim: int
) -> list[list[float]]:
    """Check that saved ranks are ``num_rows`` lists of ``dim`` finite numbers.

    ``num_rows`` is checked first, then compared with the number of rows
    before any row is read, so a count far from the rows is refused at no more
    cost than the file's size. ``loads`` runs this before ``jnp.asarray``, so
    a ragged, short or long block raises a clear ``ValueError`` and never
    becomes an array of the wrong shape, nor holds a value that isn't a
    number. Each rank is a real-number field, so a NaN or an infinity is
    refused too; that it is a multiple of 1/2 from 1 to ``num_rows``, and the
    column sums, are checked later by ``from_ranks``.

    Args:
        ranks: The parsed ``ranks`` value of a saved file.
        num_rows: The parsed ``num_rows`` value of the same file.
        dim: The number of variables d, from the file's marginals.

    Returns:
        list[list[float]]: The ranks, as floats.

    Raises:
        ValueError: If ``num_rows`` isn't a positive integer, ``ranks`` isn't
            a list of ``num_rows`` lists of ``dim`` numbers each, or a rank
            isn't finite.

    Example:
        >>> _check_saved_ranks_shape([[1, 2.0], [2.0, 1.0]], 2, 2)
        [[1.0, 2.0], [2.0, 1.0]]
        >>> _check_saved_ranks_shape([[1.0, 2.0], [2.0]], 2, 2)
        Traceback (most recent call last):
            ...
        ValueError: ranks must be num_rows = 2 rows of d = 2 numbers each
    """
    if not _is_whole(num_rows) or num_rows < 1:
        raise ValueError(f"num_rows must be a positive integer, got {num_rows!r}")
    if not (
        isinstance(ranks, list)
        and len(ranks) == num_rows
        and all(_is_row_of_numbers(row, dim) for row in ranks)
    ):
        raise ValueError(
            f"ranks must be num_rows = {num_rows} rows of d = {dim} numbers each"
        )
    # Every entry is a number now; reading each as a real refuses NaN and the
    # infinities
    return [_saved_reals("ranks", row) for row in ranks]


def _validate_ranks(ranks: jax.Array, num_rows: int) -> None:
    """Check that padded ranks are the average ranks of n rows of data.

    Each real row's rank must be finite and a multiple of 1/2 from 1 to n, and
    each column must sum to n(n + 1)/2 over the real rows, as average ranks do.
    Ranks that are multiples of 1/2 sum exactly in float64, so the column sums
    are compared exactly. The padded rows aren't read. The checks go through
    ``assert_condition``, so they raise ``ValueError`` on a direct call and
    surface as checkify errors under ``jax.jit`` or ``jax.vmap``.

    Args:
        ranks: The (n_pad, d) float64 ranks, real rows first.
        num_rows: The true row count n.

    Raises:
        ValueError: If a rank isn't finite, isn't a multiple of 1/2 from 1 to n,
            or a column doesn't sum to n(n + 1)/2, on a direct call.
        checkify.JaxRuntimeError: Under ``jax.vmap``, for the same values.

    Example:
        >>> import jax.numpy as jnp
        >>> _validate_ranks(jnp.array([[1.0, 1.5], [2.0, 1.5], [0.0, 0.0]]), 2)
        >>> _validate_ranks(jnp.array([[1.0, 1.0], [2.0, 1.0], [0.0, 0.0]]), 2)
        Traceback (most recent call last):
            ...
        ValueError: Each column of ranks must sum to n(n + 1)/2 = 3.0, got [3. 2.]
    """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
    real = (jnp.arange(ranks.shape[0]) < num_rows)[:, None]
    doubled = 2.0 * ranks
    assert_condition(
        jnp.all(jnp.isfinite(ranks) | ~real),
        "ranks must be finite",
        error=ValueError,
    )
    on_lattice = (doubled == jnp.round(doubled)) & (ranks >= 1) & (ranks <= num_rows)
    assert_condition(
        jnp.all(on_lattice | ~real),
        "ranks must be multiples of 1/2 from 1 to n = {}",
        num_rows,
        error=ValueError,
    )
    expected = num_rows * (num_rows + 1) / 2
    sums = jnp.sum(jnp.where(real, ranks, 0.0), axis=0)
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
    near 1e5.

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
    arrays in place, so no temporary grows with n_pad. Real rows come first, so
    the loop runs only the ceil(n / tile) tiles that hold one; its trip count is
    traced, so the loop is never unrolled, and its working memory is the same at
    every n_pad of at least one tile. When the tile size doesn't divide n_pad,
    the last tile ends at the last row, overlapping the one before, and its rows
    that the earlier tile covered are marked dead, so each real row is live in
    exactly one tile. The tiles run in a fixed order, so the fold's rounding
    doesn't depend on the batch. The traced trip count makes the fold a
    ``lax.while_loop``, which reverse-mode differentiation doesn't support.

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
    upper] has the quantile I^-1(I_lo + u (I_hi - I_lo)). The target
    p = I_lo + u m and its complement q = S_hi + (1 - u) m, with the mass
    m = I_hi - I_lo and S = 1 - I, are each a sum of positive terms, formed in
    log space from the whole-lattice tails (``_column_log_tails``) and the
    small-side mass (``_log_mass_from_tails``), so whichever is smaller keeps
    its relative accuracy deep in either tail, and the two-sided ``betaincinv``
    solves on that side. From -inf to +inf the mass is 1 and p is u: a ``FREE``
    variable takes the same path.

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
    # Where the terms are equal the log is -inf, and its derivative there would
    # turn reverse mode's zero cotangent of the branch not taken into a NaN, so
    # the log is taken of a gap of -1 there instead. Written so that a NaN gap
    # stays in the log, and the result stays NaN
    apart = ~(gap >= 0.0)
    log_mass = jnp.log(-jnp.expm1(jnp.where(apart, gap, -1.0)))
    return jnp.where(finite & apart, shift + log_mass, -jnp.inf)


def _equal_log_weights(
    model: "EmpiricalBetaMetalogCopula", equal: jax.Array, value_logit: jax.Array
) -> jax.Array:
    """Return each row's log weight given the ``EQUAL`` conditions alone.

    Row i's weight is 1/n times its beta densities at the ``EQUAL`` values: the
    density kernel's row score s_i restricted to the ``EQUAL`` columns,
    (R_ij - 1) log u_j + (n - R_ij) log(1 - u_j) - betaln(R_ij, n + 1 - R_ij),
    with log u_j and log(1 - u_j) exact from the logit. The logits are capped
    at +-``_LogitScale.BOUND``, where an ``EQUAL`` value inside the support
    already lies, so every real row's weight is finite, however far in a tail
    the value is.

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


def _lattice_chain(
    t: jax.Array, num_rows: jax.Array, log_norm: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the logs of what the beta tails on the rank lattice are sums of.

    Column 0 of each result holds the integer chain, column 1 the half-integer
    chain.

    Args:
        t: The query's logit, finite.
        num_rows: The true row count n.
        log_norm: The (2 n_pad,) constants from ``lattice_log_norm``.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: The logs of the (n_pad, 2) chain
        terms, -inf past a = n, of the chains' (2,) top ends and of their (2,)
        bottom ends.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._lattice import lattice_log_norm
        >>> terms, tops, bottoms = _lattice_chain(
        ...     jnp.array(0.0), jnp.array(2), lattice_log_norm(2, 64)
        ... )
        >>> # Of Beta(1, 2) below 1/2, 1/2 is its own term and 1/4 the next
        >>> [round(float(v), 12) for v in jnp.exp(terms[:3, 0])]
        [0.5, 0.25, 0.0]
        >>> round(float(jnp.exp(bottoms[0])), 12)
        0.25
    """
    num_padded_rows = log_norm.shape[0] // 2
    n = jnp.asarray(num_rows, dtype=jnp.float64)
    log_u = jax.nn.log_sigmoid(t)
    log_v = jax.nn.log_sigmoid(-t)
    a = 1.0 + 0.5 * jnp.arange(2 * num_padded_rows, dtype=jnp.float64)
    exponent = a * log_u + (n - a) * log_v - log_norm
    terms = jnp.where(a <= n, exponent, -jnp.inf).reshape(num_padded_rows, 2)
    half_top, half_bottom = _half_integer_ends(n, t)
    tops = jnp.stack([jnp.asarray(-jnp.inf), jnp.log(half_top)])
    bottoms = jnp.stack([n * log_v, jnp.log(half_bottom)])
    return terms, tops, bottoms


def _chain_tails(
    terms: jax.Array, tops: jax.Array, bottoms: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return the log lower and upper tails from a chain's log terms and ends.

    Args:
        terms: The logs of the (n_pad, 2) chain terms, from ``_lattice_chain``.
        tops: The logs of the chains' (2,) top ends.
        bottoms: The logs of the chains' (2,) bottom ends.

    Returns:
        tuple[jax.Array, jax.Array]: The (2 n_pad,) log lower tails, each the
        terms from its own up and the top end, and log upper tails, each the
        terms below its own and the bottom end.

    Example:
        >>> import jax.numpy as jnp
        >>> terms = jnp.log(jnp.array([[0.5, 0.25], [0.25, 0.5]]))
        >>> tops, bottoms = jnp.log(jnp.array([[0.0, 0.125], [0.25, 0.125]]))
        >>> [round(float(v), 12) for v in jnp.exp(_chain_tails(terms, tops, bottoms)[0])]
        [0.75, 0.875, 0.25, 0.625]
    """
    above = lax.cumlogsumexp(terms, axis=0, reverse=True)
    below = jnp.concatenate(
        [jnp.full((1, 2), -jnp.inf), lax.cumlogsumexp(terms, axis=0)[:-1]]
    )
    return (
        jnp.logaddexp(above, tops).reshape(-1),
        jnp.logaddexp(below, bottoms).reshape(-1),
    )


@jax.custom_jvp
def _log_lattice_tails(
    t: jax.Array, num_rows: jax.Array, log_norm: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return log I_u and log(1 - I_u) at every point of the rank lattice.

    The chain of ``beta_cdf_window`` summed in log space over the whole lattice
    rather than a window: on each of the two chains, log I_u at a point is the
    log of its own term, the terms above it and the chain's top end, and
    log(1 - I_u) the log of the terms strictly below it and the chain's bottom
    end. No term is dropped and nothing is subtracted, so each tail keeps its
    relative accuracy however small it is, even at ranks a window would read as
    exactly 0 or 1. The terms cost a few nanoseconds each, so the whole lattice
    costs about as much as one incomplete beta per row.

    JAX's derivative of the chain's running log sums is NaN wherever a sum is
    still -inf, and the chain's ends come from loops, so this function has a
    derivative rule of its own, ``_log_lattice_tails_jvp``. Callers read it
    from the module each time they are traced, and ``_log_lattice_tails.fun``
    is the chain without the rule, so a test can remove the rule.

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
    return _chain_tails(*_lattice_chain(t, num_rows, log_norm))


def _log_lattice_tails_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array | SymbolicZero, ...],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Differentiate ``_log_lattice_tails`` in the logit, in closed form.

    With u = sigmoid(t) and b = n + 1 - a, dI_u(a, b)/dt is the beta density
    times du/dt, u^a (1 - u)^b / B(a, b), which is the chain term T_a times
    a (1 - u). So d log I_u / dt = exp(log T_a + log a + log(1 - u) - log I_u),
    and d log(1 - I_u) / dt is minus the same over 1 - I_u: smooth functions
    of t and of the tails themselves, which come from ``_log_lattice_tails``,
    so JAX differentiates the rule again for a second derivative. The
    padding past a = n has a tangent of 0. A tangent of the constants, which a
    model holds fixed, is JAX's forward derivative of the chain with
    ``_LOWEST_LOG`` in place of log 0. The row count is an integer, so it has no
    tangent, and JAX doesn't call the rule when neither the logit nor the
    constants have one.

    Args:
        primals: The logit, the row count and the constants.
        tangents: Their tangents, a ``SymbolicZero`` for one not differentiated.

    Returns:
        tuple: The two tails and their tangents.
    """
    t, num_rows, log_norm = primals
    t_dot, _, log_norm_dot = tangents
    log_lower, log_upper = _log_lattice_tails(t, num_rows, log_norm)
    n = jnp.asarray(num_rows, dtype=jnp.float64)
    a = 1.0 + 0.5 * jnp.arange(log_norm.shape[0], dtype=jnp.float64)
    real = a <= n
    terms = []
    if not isinstance(t_dot, SymbolicZero):
        log_v = jax.nn.log_sigmoid(-t)
        log_slope = (
            a * jax.nn.log_sigmoid(t) + (n - a) * log_v - log_norm + jnp.log(a) + log_v
        )
        lower_slope = jnp.exp(jnp.where(real, log_slope - log_lower, -jnp.inf))
        upper_slope = jnp.exp(jnp.where(real, log_slope - log_upper, -jnp.inf))
        terms.append((lower_slope * t_dot, -upper_slope * t_dot))
    if not isinstance(log_norm_dot, SymbolicZero):

        def finite_chain_tails(constants: jax.Array) -> tuple[jax.Array, jax.Array]:
            chain = _lattice_chain(t, num_rows, constants)
            return _chain_tails(*(jnp.maximum(logs, _LOWEST_LOG) for logs in chain))

        _, moved = jax.jvp(finite_chain_tails, (log_norm,), (log_norm_dot,))
        terms.append(tuple(jnp.where(real, slope, 0.0) for slope in moved))
    lower_dot, upper_dot = (
        sum(parts[1:], parts[0]) for parts in zip(*terms, strict=True)
    )
    return (log_lower, log_upper), (lower_dot, upper_dot)


_log_lattice_tails.defjvp(_log_lattice_tails_jvp, symbolic_zeros=True)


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


@jax.jit
def _log_beta_tails(
    model: "EmpiricalBetaMetalogCopula", t: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return every row's log beta lower and upper tails, one logit per variable.

    Variable j's tails come from ``_column_log_tails`` at t_j, one variable
    at a time, and each row reads its pair log I_u(R_ij, n + 1 - R_ij) and
    log(1 - I_u) at its rank's lattice index 2 (R_ij - 1). An infinite logit
    gives the exact ends, log (0, 1) at -inf and log (1, 0) at +inf; the
    chain runs at the logit capped to +-``_LogitScale.BOUND``.

    The function is compiled once per shape and kept, so a direct
    ``condition`` with new values compiles nothing: ``lax.map`` compiles the
    function it is given each time it is given a new one, and a function
    defined inside an eager caller is a new one on every call.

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
    lower tail is at most 1/2, the difference of the two upper tails while the
    lower end's upper tail is, and otherwise 1 minus both small tails. The
    differences are taken in log space, so a small mass in either tail keeps
    its relative accuracy.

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
    # As in _log_diff_exp, the log of 0 is taken as -inf without its derivative,
    # and a NaN stays in the log
    some_left = ~(small_tails >= 1.0)
    middle = jnp.where(
        some_left, jnp.log1p(-jnp.where(some_left, small_tails, 0.0)), -jnp.inf
    )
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
    side that keeps precision: the difference of the two lower tails while the
    upper end's lower tail is at most 1/2, the difference of the two upper
    tails while the lower end's upper tail is, and otherwise 1 minus both small
    tails. The differences are taken in log space, so a mass of 1e-12 in either
    tail keeps its relative accuracy, and so does every row's mass, however
    small. An interval from -inf to +inf has mass 1 in every row.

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
    ``INTERVAL`` variables other than k. A row with no mass in some other
    variable's interval stays at -inf; the -inf masses are counted, not
    subtracted, so no -inf - (-inf) makes a NaN.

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
    the column's total, and the weight at index j is entry j + 1 minus entry j.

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
    """Compute an empirical beta scenario's cached leaves.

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


class _LatticeSums(NamedTuple):
    """Weighted sums over one variable's rank lattice at one logit t.

    With W_j the scenario's conditional weight at lattice point j and
    u = sigmoid(t), the sums are over every lattice point.

    Attributes:
        below: sum_j W_j I_u(a_j, n + 1 - a_j), the weight below u.
        above: sum_j W_j (1 - I_u(a_j, n + 1 - a_j)), the weight above u.
        slope: The derivative of ``below`` with respect to t.
        curvature: The second derivative of ``below`` with respect to t.
    """

    below: jax.Array
    above: jax.Array
    slope: jax.Array
    curvature: jax.Array


class _WeightedWindow(NamedTuple):
    """One rank-lattice window at a logit, with the scenario's weights on it.

    Attributes:
        window: The ``LatticeWindow``: its start, I_u and 1 - I_u.
        weights: The (size,) conditional weights W_j at the window's points.
        weight_below: The stored weight below the window.
        weight_above: The stored weight above the window; exactly 0 when the
            window reaches the last real lattice point 2n - 2, past which
            there is no weight but the stored total can differ by a rounding.
    """

    window: LatticeWindow
    weights: jax.Array
    weight_below: jax.Array
    weight_above: jax.Array


class _EndWindow(NamedTuple):
    """An interval end's weighted window, sums and cumulative upper tails.

    Attributes:
        t: The end's logit, possibly infinite.
        weighted: The ``_WeightedWindow`` at the logit capped to
            +-``_LogitScale.BOUND``.
        sums: The ``_LatticeSums`` at the end, exact at +-inf.
        prefix: The (size + 1,) partial sums of W_j (1 - I_u(a_j)) over the
            window, from 0.
    """

    t: jax.Array
    weighted: _WeightedWindow
    sums: _LatticeSums
    prefix: jax.Array


def _window_weights(
    scenario: "EmpiricalBetaConditionalMetalogCopula",
    column: jax.Array,
    start: jax.Array,
    size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return one variable's weights on a window and below and above it.

    The window's per-point weights are the differences of the stored cumulative
    weights over it, and the weights below and above it come from the same
    cumulative weights. Past the last real lattice point 2n - 2 there is no
    weight, but the stored total can differ from the entry there by a rounding,
    so a window that reaches that point has exactly 0 above it.

    Args:
        scenario: The empirical beta scenario.
        column: The variable k, an integer scalar.
        start: The window's first lattice index.
        size: The window length.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: The (size,) weights, the
        weight below the window and the weight above it.
    """
    lattice = scenario.lattice_weights
    first = (column.astype(jnp.int32), start)
    cumulative = lax.dynamic_slice(lattice, first, (1, size + 1))[0]
    reaches_top = start + size >= 2 * scenario.parent.num_rows - 1
    above = jnp.where(reaches_top, 0.0, lattice[column, -1] - cumulative[-1])
    return jnp.diff(cumulative), cumulative[0], above


def _weighted_window(
    scenario: "EmpiricalBetaConditionalMetalogCopula", column: jax.Array, t: jax.Array
) -> _WeightedWindow:
    """Return the rank-lattice window at t with one variable's weights on it.

    The window's per-point weights are the differences of the stored cumulative
    weights over it, and the weights below and above it come from the same
    cumulative weights.

    Args:
        scenario: The empirical beta scenario.
        column: The variable k, an integer scalar.
        t: The logit, a finite float64 scalar.

    Returns:
        _WeightedWindow: The window and its weights.
    """
    parent = scenario.parent
    window = beta_cdf_window(t, parent.num_rows, parent.lattice_log_norm)
    weights, weight_below, weight_above = _window_weights(
        scenario, column, window.start, window.cdf.shape[-1]
    )
    return _WeightedWindow(window, weights, weight_below, weight_above)


def _lattice_sums(
    scenario: "EmpiricalBetaConditionalMetalogCopula", column: jax.Array, t: jax.Array
) -> _LatticeSums:
    """Return one variable's weighted lattice sums at one logit.

    One rank-lattice window at t costs one chain (``beta_window_chain``),
    whatever n is. The sums are taken by parts: on each chain I_u at a point is
    the terms at and above it plus the top end, so sum_j W_j I_u(a_j) = sum_j
    T_j C_j + top sum_j W_j, with C_j the chain's weight at and below j, and
    likewise sum_j W_j (1 - I_u(a_j)) = sum_j T_j D_j + bottom sum_j W_j, with
    D_j the chain's weight strictly above j. C and D are partial sums of
    positive weights, one pass each, and no per-point CDF is formed. Below the
    window I_u is 1 and above it 0, so the weights there are added to the first
    sum and the second. A chain term times a / u is the beta density, so the
    slope is sum_j W_j T_j a_j (1 - u), with du/dt = u (1 - u), and since
    dT_a/dt = T_a (a - n u), the curvature is sum_j W_j T_j a_j (1 - u)
    (a_j - (n + 1) u).

    Args:
        scenario: The empirical beta scenario.
        column: The variable k, an integer scalar.
        t: The logit, a finite float64 scalar.

    Returns:
        _LatticeSums: The sums.
    """
    parent = scenario.parent
    chain = beta_window_chain(t, parent.num_rows, parent.lattice_log_norm)
    size = chain.terms.shape[-1]
    weights, weight_below, weight_above = _window_weights(
        scenario, column, chain.start, size
    )
    # Column c of the (size / 2, 2) layout holds the points of the chain
    # (start + c) mod 2, in order.
    pad = size % 2
    pairs = jnp.pad(weights, (0, pad)).reshape(-1, 2)
    paired_terms = jnp.pad(chain.terms, (0, pad)).reshape(-1, 2)
    at_or_below = jnp.cumsum(pairs, axis=0)
    strictly_above = jnp.concatenate(
        [lax.cumsum(pairs, axis=0, reverse=True)[1:], jnp.zeros((1, 2))]
    )
    which = (chain.start + jnp.arange(2)) % 2
    tops = jnp.stack([chain.ends[0][0], chain.ends[1][0]])[which]
    bottoms = jnp.stack([chain.ends[0][1], chain.ends[1][1]])[which]
    totals = at_or_below[-1]
    a = 1.0 + 0.5 * (chain.start + jnp.arange(size))
    densities = weights * chain.terms * a * jax.nn.sigmoid(-t)
    n = parent.num_rows.astype(jnp.float64)
    return _LatticeSums(
        below=weight_below
        + jnp.sum(paired_terms * at_or_below)
        + jnp.dot(tops, totals),
        above=weight_above
        + jnp.sum(paired_terms * strictly_above)
        + jnp.dot(bottoms, totals),
        slope=jnp.sum(densities),
        curvature=jnp.dot(densities, a - (n + 1.0) * jax.nn.sigmoid(t)),
    )


def _end_window(
    scenario: "EmpiricalBetaConditionalMetalogCopula", column: jax.Array, t: jax.Array
) -> _EndWindow:
    """Return an interval end's weighted window and sums, exact at +-inf.

    A finite end runs one window at its logit, capped to
    +-``_LogitScale.BOUND``. At -inf every weight lies above the end, and at
    +inf every weight lies below it.

    Args:
        scenario: The empirical beta scenario.
        column: The variable k, an integer scalar.
        t: The end's logit, a float64 scalar, possibly infinite.

    Returns:
        _EndWindow: The end's window, sums and partial upper-tail sums; the
        derivatives are 0 at an infinite end.
    """
    bound = _LogitScale.BOUND.value
    capped = jnp.clip(t, -bound, bound)
    weighted = _weighted_window(scenario, column, capped)
    sums = _lattice_sums(scenario, column, capped)
    total = scenario.lattice_weights[column, -1]
    low, high = (t == -jnp.inf), (t == jnp.inf)
    sums = _LatticeSums(
        below=jnp.where(low, 0.0, jnp.where(high, total, sums.below)),
        above=jnp.where(low, total, jnp.where(high, 0.0, sums.above)),
        slope=jnp.where(low | high, 0.0, sums.slope),
        curvature=jnp.where(low | high, 0.0, sums.curvature),
    )
    upper_tails = weighted.weights * weighted.window.complement
    prefix = jnp.concatenate([jnp.zeros(1), jnp.cumsum(upper_tails)])
    return _EndWindow(t=t, weighted=weighted, sums=sums, prefix=prefix)


def _column_ends(
    scenario: "EmpiricalBetaConditionalMetalogCopula", column: jax.Array
) -> tuple[_EndWindow, _EndWindow]:
    """Return one variable's weighted windows at its interval's ends.

    An ``INTERVAL`` variable's ends are its lower and upper logits; any other
    variable's interval is the whole line, from -inf to +inf.

    Args:
        scenario: The empirical beta scenario.
        column: The variable k, an integer scalar.

    Returns:
        tuple[_EndWindow, _EndWindow]: The lower and upper ends.
    """
    interval = scenario.modes[column] == ConditionMode.INTERVAL
    lower = jnp.where(interval, scenario.lower_logit[column], -jnp.inf)
    upper = jnp.where(interval, scenario.upper_logit[column], jnp.inf)
    return _end_window(scenario, column, lower), _end_window(scenario, column, upper)


def _uniform_tails(ends: tuple[_EndWindow, _EndWindow], t: jax.Array) -> _LatticeSums:
    """Return the CDF pair of the uniform law on the interval, at logits t.

    The fallback of ``_conditional_tails`` where every row's mass on the
    interval underflows in the window's arithmetic, below about 1e-308 of its
    weight: far past the 1e-12 interval probability down to which the accuracy
    is promised, so results need only be valid. The masses are formed in log
    space on their small sides (``_log_mass_from_tails``), so the result is in
    [0, 1], non-decreasing in t, 0 at the lower end and 1 at the upper end.

    Args:
        ends: The interval's lower and upper ends.
        t: The query logits.

    Returns:
        _LatticeSums: The uniform CDF as ``below``, its complement as
        ``above``, its derivative with respect to t, and a curvature of 0.

    Example:
        >>> import jax.numpy as jnp
        >>> ends = tuple(
        ...     _EndWindow(t=jnp.array(end), weighted=None, sums=None, prefix=None)
        ...     for end in (0.0, jnp.inf)
        ... )
        >>> tails = _uniform_tails(ends, jnp.array([0.0, jnp.log(3.0)]))
        >>> [round(float(g), 12) for g in tails.below]  # u = 1/2 and 3/4
        [0.0, 0.5]
    """

    def log_tails(logit: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.nn.log_sigmoid(logit), jax.nn.log_sigmoid(-logit)

    lower, upper = log_tails(ends[0].t), log_tails(ends[1].t)
    at_t = log_tails(t)
    log_mass = _log_mass_from_tails(lower, upper)
    return _LatticeSums(
        below=jnp.exp(_log_mass_from_tails(lower, at_t) - log_mass),
        above=jnp.exp(_log_mass_from_tails(at_t, upper) - log_mass),
        slope=jnp.exp(at_t[0] + at_t[1] - log_mass),
        curvature=jnp.zeros_like(t),
    )


def _conditional_tails(
    ends: tuple[_EndWindow, _EndWindow], sums: _LatticeSums, t: jax.Array
) -> _LatticeSums:
    """Return G_k, 1 - G_k and their derivatives from the lattice sums.

    With A and B the weight below and above a logit, the mass of (lower, t] is
    A(t) - A(lower) = B(lower) - B(t), and that of (t, upper] is
    A(upper) - A(t) = B(t) - B(upper). Each difference is taken from the side
    whose end term is smaller, so the cancellation is at most a rounding of the
    smaller end's weight: for an upper-tail interval the weight below its end
    can be 1/P times the interval's, and there the upper sums are used. The two
    masses are then divided by their sum, so G_k and 1 - G_k add to 1, G_k is
    exactly 0 at the lower end and 1 - G_k exactly 0 at the upper end. Where
    that sum is 0, every row's mass on the interval having underflowed, the
    uniform law on the interval stands in (``_uniform_tails``), so results stay
    valid.

    Args:
        ends: The interval's lower and upper ends.
        sums: The sums at the query logits.
        t: The query logits.

    Returns:
        _LatticeSums: G_k as ``below``, 1 - G_k as ``above``, and the first
        and second derivatives of G_k with respect to t.
    """
    lower, upper = ends[0].sums, ends[1].sums
    below = jnp.where(
        lower.below <= lower.above, sums.below - lower.below, lower.above - sums.above
    )
    above = jnp.where(
        upper.above <= upper.below, sums.above - upper.above, upper.below - sums.below
    )
    below, above = jnp.maximum(below, 0.0), jnp.maximum(above, 0.0)
    mass = below + above
    tails = _LatticeSums(
        below / mass, above / mass, sums.slope / mass, sums.curvature / mass
    )
    fallback = _uniform_tails(ends, t)
    return jax.tree.map(
        lambda value, uniform: jnp.where(mass > 0.0, value, uniform), tails, fallback
    )


def _column_tails(
    scenario: "EmpiricalBetaConditionalMetalogCopula",
    column: jax.Array,
    ends: tuple[_EndWindow, _EndWindow],
    t: jax.Array,
) -> _LatticeSums:
    """Return one variable's conditional CDF pair at a tile of logits.

    Args:
        scenario: The empirical beta scenario.
        column: The variable k, an integer scalar.
        ends: k's interval ends, from ``_column_ends``.
        t: The (T,) finite logits.

    Returns:
        _LatticeSums: The (T,) G_k, 1 - G_k and the derivatives of G_k, as
        ``_conditional_tails`` gives them.
    """
    sums = jax.vmap(lambda point: _lattice_sums(scenario, column, point))(t)
    return _conditional_tails(ends, sums, t)


def _end_tails(end: _EndWindow, index: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return I and 1 - I at an interval end, at given lattice indices.

    Inside the end's window they are the window's values; below it I is 1,
    above it 0, and at an infinite end they are exact.

    Args:
        end: The interval end.
        index: Lattice indices j.

    Returns:
        tuple[jax.Array, jax.Array]: I_x(a_j) and 1 - I_x(a_j).
    """
    window = end.weighted.window
    size = window.cdf.shape[-1]
    offset = index - window.start
    position = jnp.clip(offset, 0, size - 1)
    below = jnp.where(offset < 0, 1.0, 0.0)
    inside = (offset >= 0) & (offset < size)
    lower = jnp.where(inside, window.cdf[position], below)
    lower = jnp.where(end.t == -jnp.inf, 0.0, jnp.where(end.t == jnp.inf, 1.0, lower))
    upper = jnp.where(inside, window.complement[position], 1.0 - below)
    upper = jnp.where(end.t == -jnp.inf, 1.0, jnp.where(end.t == jnp.inf, 0.0, upper))
    return lower, upper


def _weight_above_end(
    scenario: "EmpiricalBetaConditionalMetalogCopula",
    column: jax.Array,
    end: _EndWindow,
    index: jax.Array,
) -> jax.Array:
    """Return sum over j < index of W_j (1 - I_x(a_j)), x an interval end.

    It is the weight of the lattice points below ``index`` that lies above
    x: the end's partial sums inside its window, 0 below it, and the stored
    weights themselves past it, where 1 - I_x is 1.

    Args:
        scenario: The empirical beta scenario.
        column: The variable k, an integer scalar.
        end: The interval end.
        index: Lattice indices from 0 to 2 n_pad.

    Returns:
        jax.Array: The weights, of the shape of ``index``.
    """
    lattice = scenario.lattice_weights
    weighted = end.weighted
    size = weighted.weights.shape[-1]
    stop = weighted.window.start + size
    inside = end.prefix[jnp.clip(index - weighted.window.start, 0, size)]
    past = jnp.where(
        (index > stop) & (weighted.weight_above > 0.0),
        lattice[column, index] - lattice[column, stop],
        0.0,
    )
    finite = inside + jnp.maximum(past, 0.0)
    whole = lattice[column, index]
    return jnp.where(end.t == -jnp.inf, whole, jnp.where(end.t == jnp.inf, 0.0, finite))


def _component_quantile_logits(
    scenario: "EmpiricalBetaConditionalMetalogCopula",
    ends: tuple[_EndWindow, _EndWindow],
    index: jax.Array,
    place: jax.Array,
) -> jax.Array:
    """Return one lattice point's truncated beta quantiles, as logits.

    The point a = 1 + j/2 holds Beta(a, n + 1 - a), truncated to the interval;
    its quantile at ``place`` is I^-1(I_lo + place m) with m the interval's
    mass, from the ends' windows, and the complement formed as
    1 - I_hi + (1 - place) m, so whichever is smaller is a sum of positive
    terms.

    Args:
        scenario: The empirical beta scenario.
        ends: The interval's lower and upper ends.
        index: The (T,) lattice indices j.
        place: The (T,) probabilities inside the truncated beta.

    Returns:
        jax.Array: The (T,) logits.
    """
    below_lower, above_lower = _end_tails(ends[0], index)
    below_upper, above_upper = _end_tails(ends[1], index)
    mass = jnp.where(
        below_upper <= _SMALL_SIDE,
        below_upper - below_lower,
        jnp.where(
            above_lower <= _SMALL_SIDE,
            above_lower - above_upper,
            1.0 - below_lower - above_upper,
        ),
    )
    p = below_lower + place * mass
    q = above_upper + (1.0 - place) * mass
    n = scenario.parent.num_rows.astype(jnp.float64)
    ranks = jnp.clip(1.0 + 0.5 * index, 1.0, n)
    return _beta_quantile_logits((ranks, p, q), n)


def _quantile_start_logits(
    scenario: "EmpiricalBetaConditionalMetalogCopula",
    column: jax.Array,
    ends: tuple[_EndWindow, _EndWindow],
    p: jax.Array,
) -> jax.Array:
    """Return a start for the quantile from the cumulative lattice weights.

    Variable k's conditional law is a mixture over its lattice points, with
    point j's share W_j m_j, m_j its beta's mass on the interval. The
    cumulative shares are the weight of the points below j above the lower
    end minus that above the upper end (``_weight_above_end``), so a
    bisection over the lattice, one read per step, finds the point at which
    they reach p of the total, and p's place inside that point's share. The
    start is that point's truncated beta quantile at the place
    (``_component_quantile_logits``): exact when one point holds all the
    weight, and within about one point's spread of the quantile when the
    weight is spread over many. The bisection holds nothing of the
    lattice's size.

    Args:
        scenario: The empirical beta scenario.
        column: The variable k, an integer scalar.
        ends: k's interval ends.
        p: The (T,) probabilities.

    Returns:
        jax.Array: The (T,) start logits.
    """

    def share_below(index: jax.Array) -> jax.Array:
        lower, upper = ends
        return _weight_above_end(scenario, column, lower, index) - _weight_above_end(
            scenario, column, upper, index
        )

    last = scenario.lattice_weights.shape[-1] - 1
    target = p * share_below(jnp.asarray(last))

    def bisect(
        _: int, bounds: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        low, high = bounds
        middle = (low + high) // 2
        reached = share_below(middle) >= target
        return jnp.where(reached, low, middle), jnp.where(reached, middle, high)

    init = (jnp.zeros(p.shape, jnp.int32), jnp.full(p.shape, last, jnp.int32))
    low, high = lax.fori_loop(0, last.bit_length(), bisect, init)
    before, through = share_below(low), share_below(high)
    eps = _UniformClamp.EPS.value
    place = jnp.clip((target - before) / (through - before), eps, 1.0 - eps)
    return _component_quantile_logits(scenario, ends, low, place)


def _quantile_steps(
    sums: _LatticeSums, p: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the small-side residual of G_k(t) = p and two candidate steps.

    Where G_k(t) is at most 1/2 the residual is r = log G_k(t) - log p, and
    elsewhere r = log(1 - p) - log(1 - G_k(t)): both have the sign of
    G_k(t) - p. On the log scale a beta mixture's tail is close to linear in
    t, so the first step is Newton's on r, -r / r', with Halley's correction
    1 / (1 - r r'' / (2 r'^2)) where that factor is between 2/3 and 2. Next
    to a finite interval end G_k is instead close to linear in t, where the
    second step, Newton's on G_k itself, -(G_k - p) / G_k' (formed from
    1 - G_k on the upper side), converges at once.

    Args:
        sums: G_k, 1 - G_k and G_k's derivatives at the iterates.
        p: The probabilities.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: The residuals, the log-scale
        steps and the linear steps.
    """
    lower_side = sums.below <= _SMALL_SIDE
    side = jnp.where(lower_side, sums.below, sums.above)
    residual = jnp.where(
        lower_side,
        jnp.log(sums.below) - jnp.log(p),
        jnp.log1p(-p) - jnp.log(sums.above),
    )
    first = sums.slope / side
    second = sums.curvature / side - jnp.where(lower_side, 1.0, -1.0) * first**2
    newton = -residual / first
    correction = residual * second / (2.0 * first**2)
    halley = jnp.abs(correction) <= _SMALL_SIDE
    gap = jnp.where(lower_side, sums.below - p, (1.0 - p) - sums.above)
    return (
        residual,
        jnp.where(halley, newton / (1.0 - correction), newton),
        -gap / sums.slope,
    )


def _first_inside(
    candidates: tuple[jax.Array, ...], low: jax.Array, high: jax.Array
) -> jax.Array:
    """Return the first candidate inside [low, high], or the last candidate.

    Args:
        candidates: Candidate points, the last of them inside the bracket.
        low: The bracket's lower ends.
        high: The bracket's upper ends.

    Returns:
        jax.Array: The chosen points; a NaN candidate is never inside.

    Example:
        >>> import jax.numpy as jnp
        >>> candidates = (jnp.array([5.0, 0.5]), jnp.array([0.2, 0.7]), 0.5)
        >>> _first_inside(candidates, 0.0, 1.0).tolist()
        [0.2, 0.5]
    """
    chosen = candidates[-1]
    for candidate in reversed(candidates[:-1]):
        inside = (candidate >= low) & (candidate <= high)
        chosen = jnp.where(inside, candidate, chosen)
    return chosen


class _Bracket(NamedTuple):
    """A bracket around each root, with the residuals at its ends.

    Attributes:
        low: The lower ends, where the residual is negative.
        high: The upper ends, where it isn't.
        low_residual: The residuals at ``low``; -inf before any is known.
        high_residual: The residuals at ``high``; +inf before any is known.
        moved_low: Whether the last step moved the lower end.
    """

    low: jax.Array
    high: jax.Array
    low_residual: jax.Array
    high_residual: jax.Array
    moved_low: jax.Array


def _narrow(bracket: _Bracket, t: jax.Array, residual: jax.Array) -> _Bracket:
    """Move the bracket's end on the residual's side to t (Illinois rule).

    When the same end moves twice in a row, the other end's residual is
    halved, so the false-position point leaves a stalled end behind
    (Dowell & Jarratt 1971).

    Args:
        bracket: The bracket.
        t: The iterates, inside the bracket.
        residual: The residuals at t.

    Returns:
        _Bracket: The narrowed bracket.
    """
    below = residual < 0.0
    return _Bracket(
        low=jnp.where(below, t, bracket.low),
        high=jnp.where(below, bracket.high, t),
        low_residual=jnp.where(
            below,
            residual,
            jnp.where(
                bracket.moved_low, bracket.low_residual, 0.5 * bracket.low_residual
            ),
        ),
        high_residual=jnp.where(
            below,
            jnp.where(
                bracket.moved_low, 0.5 * bracket.high_residual, bracket.high_residual
            ),
            residual,
        ),
        moved_low=below,
    )


def _false_position(bracket: _Bracket) -> jax.Array:
    """Return where the line through the bracket's ends crosses 0.

    Args:
        bracket: The bracket.

    Returns:
        jax.Array: The points; NaN where an end's residual isn't finite, as
        before the end is first evaluated.
    """
    width = bracket.high - bracket.low
    span = bracket.high_residual - bracket.low_residual
    point = bracket.low - bracket.low_residual * width / span
    return jnp.where(jnp.isfinite(span), point, jnp.nan)


def _newton_quantile_logits(
    tails: Callable[[jax.Array], _LatticeSums],
    p: jax.Array,
    start: jax.Array,
    bracket: tuple[jax.Array, jax.Array],
) -> jax.Array:
    """Return the bracketed Newton solve of G_k(t) = p on the logit scale.

    Each step evaluates G_k and its first two derivatives once and narrows the
    bracket on the sign of the small-side residual (``_quantile_steps``). It
    then takes the first of these that lands inside the bracket: Halley's step
    on the log scale, Newton's with the curvature correction the same chain
    gives; Newton's step on G_k itself; the false-position point of the
    bracket's ends, with the Illinois rule (``_narrow``); and the bisection
    step. A conditional law with gaps between its rows' betas has flat
    stretches where Newton's step lands far off, and there the false position
    recovers in a step where bisection would take several. There are
    ``_ConditionalPpf.NEWTON_STEPS`` steps, the same for every point, so a
    point's result doesn't depend on the others in its tile.

    Args:
        tails: Maps (T,) logits to G_k, 1 - G_k and G_k's derivatives.
        p: The (T,) probabilities.
        start: The (T,) start logits.
        bracket: The lowest and highest logits the solution may take.

    Returns:
        jax.Array: The (T,) logits.

    References:
        Dowell, M., & Jarratt, P. (1971). A modified regula falsi method for
        computing the root of an equation. BIT Numerical Mathematics, 11(2),
        168-174. https://doi.org/10.1007/BF01934364
    """

    def step(_: int, state: tuple[jax.Array, _Bracket]) -> tuple[jax.Array, _Bracket]:
        t, ends = state
        residual, log_step, linear_step = _quantile_steps(tails(t), p)
        ends = _narrow(ends, t, residual)
        candidates = (
            t + log_step,
            t + linear_step,
            _false_position(ends),
            0.5 * (ends.low + ends.high),
        )
        return _first_inside(candidates, ends.low, ends.high), ends

    low = jnp.broadcast_to(bracket[0], p.shape)
    high = jnp.broadcast_to(bracket[1], p.shape)
    init = _Bracket(
        low=low,
        high=high,
        low_residual=jnp.full(p.shape, -jnp.inf),
        high_residual=jnp.full(p.shape, jnp.inf),
        moved_low=jnp.zeros(p.shape, bool),
    )
    steps = _ConditionalPpf.NEWTON_STEPS.value
    t, _ = lax.fori_loop(0, steps, step, (jnp.clip(start, low, high), init))
    return t


def _lattice_log_coefficients(
    scenario: "EmpiricalBetaConditionalMetalogCopula",
) -> jax.Array:
    """Return each variable's log mixture coefficients on its rank lattice.

    Entry (k, j) is log W_kj - betaln(a_j, n + 1 - a_j), with a_j = 1 + j/2
    and W_kj the scenario's conditional weight at lattice point j, the
    difference of the stored cumulative weights. The log beta function is the
    model's ``lattice_log_norm`` less log a_j, which keeps its accuracy at
    ranks near 1e5. A lattice point with no weight, or past a = n, is -inf.

    Args:
        scenario: The empirical beta scenario.

    Returns:
        jax.Array: The (d, 2 n_pad) log coefficients.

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
        >>> scenario = model.condition([ConditionMode.FREE] * 2, [0.0] * 2, [0.0] * 2)
        >>> # Weights 1/2 on Beta(1, 2) and Beta(2, 1), each with betaln = -log 2
        >>> jnp.round(jnp.exp(_lattice_log_coefficients(scenario)[:, :3]), 12).tolist()
        [[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]
    """
    parent = scenario.parent
    log_norm = parent.lattice_log_norm
    a = 1.0 + 0.5 * jnp.arange(log_norm.shape[0], dtype=jnp.float64)
    weights = jnp.diff(scenario.lattice_weights, axis=-1)
    live = (weights > 0.0) & (a <= parent.num_rows)
    log_weights = jnp.log(jnp.where(live, weights, 1.0))
    return jnp.where(live, log_weights + jnp.log(a) - log_norm, -jnp.inf)


def _column_log_densities(
    coefficients: jax.Array, num_rows: jax.Array, t: jax.Array
) -> jax.Array:
    """Return one variable's beta mixture log density at a tile of logits.

    The mixture is sum_j W_j u^(a_j - 1) (1 - u)^(n - a_j) / B(a_j,
    n + 1 - a_j) over the rank lattice, at u = sigmoid(t), taken as a
    logsumexp of the coefficients plus (a_j - 1) log u + (n - a_j) log(1 - u),
    with log u and log(1 - u) exact in both tails.

    Args:
        coefficients: The variable's (2 n_pad,) log coefficients, from
            ``_lattice_log_coefficients``.
        num_rows: The true row count n.
        t: The (tile,) finite logits.

    Returns:
        jax.Array: The (tile,) log densities with respect to u.

    Example:
        >>> import jax.numpy as jnp
        >>> # Beta(1, 2) and Beta(2, 1) with weight 1/2 each: density 1
        >>> coefficients = jnp.array([0.0, -jnp.inf, 0.0, -jnp.inf])
        >>> t = jnp.array([-2.0, 0.0, 3.0])
        >>> jnp.round(jnp.exp(_column_log_densities(coefficients, 2, t)), 12).tolist()
        [1.0, 1.0, 1.0]
    """
    n = jnp.asarray(num_rows, dtype=jnp.float64)
    a = 1.0 + 0.5 * jnp.arange(coefficients.shape[0], dtype=jnp.float64)
    log_u = jax.nn.log_sigmoid(t)[:, None]
    log_v = jax.nn.log_sigmoid(-t)[:, None]
    exponents = coefficients + (a - 1.0) * log_u + (n - a) * log_v
    return logsumexp(exponents, axis=-1)


@jax.jit
def _conditional_marginal_log_densities(
    scenario: "EmpiricalBetaConditionalMetalogCopula", t: jax.Array
) -> jax.Array:
    """Return each variable's conditional log density, compiled.

    Column k is the beta mixture of ``_column_log_densities`` over k's
    conditional lattice weights, at the logits t[:, k]: -inf at an infinite
    logit and, for an ``INTERVAL`` variable, outside (lower, upper]; exactly 0
    for an ``EQUAL`` variable, whose mixture isn't computed. The variables go
    through ``lax.map`` one at a time, and each variable's logits through
    query tiles of at most ``_Blocks.QUERY`` points that hold about
    ``_Blocks.MIXTURE_TERMS`` mixture terms, so the working memory grows with
    neither T nor d. The function is compiled once per shape, so an eager call
    and a call under ``jax.jit`` run the same code.

    Args:
        scenario: The empirical beta scenario.
        t: The (T, d) copula-scale logits; any may be infinite.

    Returns:
        jax.Array: The (T, d) conditional log densities with respect to u.
    """
    coefficients = _lattice_log_coefficients(scenario)
    num_rows = scenario.parent.num_rows
    lattice_size = coefficients.shape[-1]
    tile = max(1, min(_Blocks.QUERY.value, _Blocks.MIXTURE_TERMS.value // lattice_size))
    equal = scenario.modes == ConditionMode.EQUAL
    infinite = jnp.isinf(t)
    finite_t = jnp.where(infinite, 0.0, t)

    def column(arguments: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        is_equal, column_coefficients, logits = arguments
        return lax.cond(
            is_equal,
            jnp.zeros_like,
            lambda points: _map_query_tiles(
                lambda block: _column_log_densities(
                    column_coefficients, num_rows, block
                ),
                points,
                tile,
            ),
            logits,
        )

    log_density = lax.map(column, (equal, coefficients, finite_t.T)).T
    interval = scenario.modes == ConditionMode.INTERVAL
    inside = (t > scenario.lower_logit) & (t <= scenario.upper_logit)
    supported = ~infinite & (inside | ~interval)
    return jnp.where(equal, 0.0, jnp.where(supported, log_density, -jnp.inf))


@struct.dataclass
class EmpiricalBetaMetalogCopula(MetalogCopula):
    """Metalog marginals joined by the empirical beta copula.

    The copula is the mixture, with weight 1/n per row, of products of beta
    distributions: row i puts Beta(R_ij, n + 1 - R_ij) on variable j, where R_ij
    is the row's average rank in column j (Segers, Sibuya & Tsukahara 2017).
    Build a model with ``fit_copula`` or ``loads``, which both go through
    ``_from_padded_ranks``, ``loads`` by way of ``from_ranks``; the constructor
    checks the padded ranks and builds the mask and the per-model constants.

    With tied data the ranks are averages and can be halves, and the model is
    the average-rank empirical beta copula. Its density still integrates to 1
    and its CDF is still a valid CDF, but its margins are close to uniform, not
    exactly uniform. Exact uniform margins hold only for data without ties.

    The padded row count is static, so a new n in the same power-of-two band
    doesn't compile anew; the true row count is a traced leaf. A model fitted
    at that n is evaluated, sampled and conditioned by the kernels compiled for
    the band, and neither new ranks nor a new ``row_stream_id`` compile
    anything (stated in full in ``metalog_jax.copula.fit``). Real rows come
    first and padded rows last, so a sampled row index below n is a real row.

    ``rvs`` and ``copula_rvs`` take either PRNG, and key every stream by an ID,
    never by a column position:

    - ``HDRPRNGParameters``: variable j draws the HDR stream whose
      ``variable`` coordinate is ``variable_ids[j]``, and the row choice the
      one whose ``variable`` is ``row_stream_id``. Draw i uses trial
      ``trial + i``, and the entity, time and agent are as given. The
      ``variable`` given in the parameters is ignored.
    - ``JaxUniformDistributionParameters``: the same, with the key
      ``fold_in(PRNGKey(seed), ID)`` for each ID.

    Draw i's row is min(floor(u_row n), n - 1), and its value of variable j is
    the Beta(R_ij, n + 1 - R_ij) quantile at u_j. Identical uniforms give
    identical samples with either PRNG. Reordering the variables (same data,
    IDs and row stream ID) changes no stream and gives the same samples with
    the columns reordered. Adding a variable changes no other variable's
    stream; the samples can still change, because the default ``row_stream_id``
    moves when the new ID is the largest, and it is ``row_stream_id`` given at
    the fit that keeps the row choices. Under ``jax.vmap`` over the seed or the
    HDR coordinates each slice is the sample of its own parameters alone.
    "Identical" and "the same" are bit for bit, on one backend.

    ``condition`` returns an ``EmpiricalBetaConditionalMetalogCopula``, whose
    docstring warns that conditions in the data's tails rest on few rows.

    ``MetalogCopula`` says how the model can be differentiated. To
    differentiate in ``ranks``, replace ``log_beta_norm`` with them. The joint
    CDF reads the ranks only as positions on a lattice, so its derivative in a
    rank is 0, in both modes.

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
            and sampling chains; entries past a = n are 0. Rebuilt at load,
            never saved.
        row_stream_id: The int64 stream ID of the sampling row choice, from
            0 to ``_StreamIds.MAX`` and equal to no variable ID.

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

        Sampling with the HDR generator. Draw i uses trial ``trial + i``, so
        sampling from trial 2 gives the draws after the first from trial 1:

        >>> from metalog_jax.base import MetalogRandomVariableParameters
        >>> from metalog_jax.utils import HDRPRNGParameters
        >>> from metalog_jax.utils import JaxUniformDistributionParameters
        >>> def hdr(trial):
        ...     prng_params = HDRPRNGParameters(trial=trial, entity=3)
        ...     return MetalogRandomVariableParameters(prng_params=prng_params, size=4)
        >>> samples = model.rvs(hdr(1))
        >>> samples.shape
        (4, 2)
        >>> bool(jnp.allclose(model.rvs(hdr(2))[:3], samples[1:], rtol=1e-12))
        True

        The first draw's row comes from the stream of ``row_stream_id``, 206,
        and its variable 0 from the stream of that variable's ID, 101: the
        Beta(R, n + 1 - R) quantile of the row's rank R, with n = 3:

        >>> from metalog_jax.utils import hdrprng
        >>> def first_uniform(stream_id):
        ...     coordinates = HDRPRNGParameters(trial=1, entity=3, variable=stream_id)
        ...     return hdrprng(coordinates)
        >>> rank = model.ranks[int(first_uniform(206) * 3), 0]
        >>> u = first_uniform(101)
        >>> quantile, _ = betaincinv(rank, 4.0 - rank, u, 1.0 - u)
        >>> sample = model.copula_rvs(hdr(1))[0, 0]
        >>> bool(jnp.isclose(sample, quantile, rtol=1e-12, atol=0.0))
        True

        Sampling with jax.random, from the key folded with each ID:

        >>> seeded = MetalogRandomVariableParameters(
        ...     prng_params=JaxUniformDistributionParameters(seed=7), size=4
        ... )
        >>> model.copula_rvs(seeded).shape
        (4, 2)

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
            variable_ids: The d distinct stream IDs, from 0 to
                ``_StreamIds.MAX``.
            row_stream_id: The stream ID of the row choice, from 0 to
                ``_StreamIds.MAX`` and equal to no variable ID.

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
        num_rows = ranks.shape[0]
        padded, _ = pad_rows(ranks, padded_row_count(num_rows))
        return cls._from_padded_ranks(
            padded,
            num_rows,
            marginals=marginals,
            variable_ids=variable_ids,
            row_stream_id=row_stream_id,
        )

    @classmethod
    def _from_padded_ranks(
        cls,
        padded: jax.Array,
        num_rows: int,
        *,
        marginals: Sequence[MetalogBase],
        variable_ids: chex.Array | Sequence[int],
        row_stream_id: chex.Numeric,
    ) -> "EmpiricalBetaMetalogCopula":
        """Build a model from ranks already padded, after checking them.

        ``from_ranks`` pads and calls this, and ``fit_copula`` calls it with
        the padded ranks its rank kernel gives, so a fit never slices the ranks
        back to n rows: an eager slice is compiled once per distinct n, and
        every step here reads the padded shape, compiled once per band of n.

        Args:
            padded: The (n_pad, d) float64 average ranks, real rows first, with
                n_pad = ``padded_row_count(num_rows)``.
            num_rows: The true row count n, a plain Python integer.
            marginals: The d fitted metalog marginals, in column order.
            variable_ids: The d distinct stream IDs, from 0 to
                ``_StreamIds.MAX``.
            row_stream_id: The stream ID of the row choice, from 0 to
                ``_StreamIds.MAX`` and equal to no variable ID.

        Returns:
            EmpiricalBetaMetalogCopula: The model.

        Raises:
            ValueError: If the static sizes disagree, or (on a direct call) a
                rank or stream ID check fails.
            checkify.JaxRuntimeError: Under ``jax.vmap``, if a value check fails.
        """  # noqa: DOC502, DOC503 -- assert_condition and the dataclass raise these
        num_padded_rows, dim = padded.shape
        _validate_ranks(padded, num_rows)
        _validate_stream_ids(variable_ids, row_stream_id)
        mask = jnp.arange(num_padded_rows) < num_rows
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
        data's row order, and the row stream ID. Ranks don't reveal the data's
        values, so no data value is saved. The padded row count, the mask,
        ``log_beta_norm`` and ``lattice_log_norm`` all follow from the ranks
        and the current row padding, so they're rebuilt at load rather than
        saved, and a later change to the padding never breaks a file.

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
        ``row_stream_id``: ``num_rows`` a positive integer equal to the number
        of rank rows, compared before the ranks are read; ``ranks`` that many
        rows of d finite numbers; ``row_stream_id`` an integer. The model is
        then built through ``from_ranks``, as a fit is, which checks that each
        rank is a multiple of 1/2 from 1 to ``num_rows`` and each column sums
        to n(n + 1)/2, that the row stream ID is from 0 to ``_StreamIds.MAX``,
        the stream range, and equal to no variable ID, and rebuilds the
        padding, the mask and the per-model constants.

        Args:
            parameters: The file's ``parameters`` object, a dict whose keys are
                unchecked.
            marginals: The d marginals, rebuilt and re-certified.
            variable_ids: The (d,) int64 IDs, already checked to be distinct
                and in the stream range.

        Returns:
            EmpiricalBetaMetalogCopula: The model.

        Raises:
            ValueError: If the block's keys are wrong, ``num_rows`` isn't a
                positive integer, ``ranks`` has the wrong shape or a rank isn't
                a finite number, ``row_stream_id`` isn't an integer, or a rank
                or the row stream ID fails ``from_ranks``'s checks.
        """  # noqa: DOC502 -- the helpers and from_ranks raise these
        parameters = _check_json_keys("parameters", parameters, _PARAMETER_KEYS)
        ranks = _check_saved_ranks_shape(
            parameters["ranks"], parameters["num_rows"], len(marginals)
        )
        return cls.from_ranks(
            ranks=jnp.asarray(ranks, dtype=jnp.float64),
            marginals=marginals,
            variable_ids=variable_ids,
            row_stream_id=_saved_whole("row_stream_id", parameters["row_stream_id"]),
        )

    def _copula_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the empirical beta copula log density at sigmoid(t), one tile.

        Row i's log density is s_i = [L | L'] [R_i - 1 | n - R_i]^T - c_i,
        where L = log_sigmoid(t) and L' = log_sigmoid(-t) are log u and
        log(1 - u), exact in both tails, and c_i is ``log_beta_norm``. The
        copula log density is the logsumexp over rows of s_i - log n, with
        padded rows at -inf (Segers, Sibuya & Tsukahara 2017, eq. 2.4). The
        rows run through ``_fold_row_tiles`` with an online logsumexp, so
        working memory is O(T x ``_Blocks.ROW``), whatever n_pad. Each point's
        result depends only on its own logits.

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
        n + 1 - R_ij) at u_j (Segers, Sibuya & Tsukahara 2017, eq. 2.2). Each
        query point and variable gets one rank-lattice window,
        ``beta_cdf_window``, so the tile holds T x d windows of WINDOW x
        sqrt(n_pad) points. The rows then run through ``_fold_row_tiles``: each
        row gathers its d factors from the windows by rank, multiplies them and
        adds the product, if the row is live, to a running sum, which is
        divided by n at the end. The factors are I_u itself, a sum of positive
        chain terms, so each keeps its relative accuracy. Working memory is O(T
        x d x (``_Blocks.ROW`` + WINDOW x sqrt(n_pad))), whatever the number of
        query points. Each point's result depends only on its own logits.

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
        transform. The quantile comes from the two-sided ``betaincinv`` as the
        pair (x, 1 - x), and the logit is log(x) - log(1 - x); ``rvs`` and
        ``copula_rvs`` clamp it.

        All d + 1 streams come from one call of ``_stream_uniforms`` with the
        IDs ``variable_ids`` and ``row_stream_id``, which is the kernel's only
        source of randomness. With ``HDRPRNGParameters`` a stream is the HDR
        generator's at the ``variable`` coordinate equal to the ID, draw i at
        trial ``trial + i``; with ``JaxUniformDistributionParameters`` it is
        jax.random's from the key ``fold_in(PRNGKey(seed), ID)``. Identical
        uniforms give identical logits with either.

        Variable j's sample depends only on the row choice, its own rank, its
        own uniform and, in ``rvs``, its own marginal: nothing sums over the
        variables. The columns go through ``lax.map`` one at a time, so each
        column's arithmetic runs in the same compiled kernel on the same shapes
        whatever d is and wherever the column sits. So, for one seed and one
        backend, reordering the variables (same data, IDs and row stream ID)
        permutes the samples' columns bit for bit, and adding a variable with
        ``row_stream_id`` given leaves the other columns bit for bit the same.
        Adding a variable without it can move the default row stream ID, and so
        every row choice. The guarantee covers the joint model's sampling, not
        a conditioned scenario's, whose row weights are summed in column order.

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the copula samples.

        Raises:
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
        at least 1e-300 (``_Floors.LOG_INTERVAL_PROBABILITY``); a condition
        with ``EQUAL`` and ``FREE`` modes alone is never rejected here, however
        far in a tail its values are. The modes enter only as masks, so the
        hook runs under ``jax.jit``, ``jax.vmap`` and ``jax.eval_shape`` with
        the modes traced.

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


# The fields of a scenario that hold its interval ends' logits, which move with
# the marginals' coefficients
_INTERVAL_LOGIT_FIELDS: Final = ("lower_logit", "upper_logit")


def _conditional_cdf_kernel(
    scenario: "EmpiricalBetaConditionalMetalogCopula", t: jax.Array
) -> jax.Array:
    """Return each variable's conditional CDF at one tile of logits.

    The kernel of ``EmpiricalBetaConditionalMetalogCopula._conditional_cdf_logits``,
    which describes it.

    Args:
        scenario: The empirical beta scenario.
        t: The (T, d) logits, capped to +-``_LogitScale.BOUND``.

    Returns:
        jax.Array: The (T, d) conditional CDFs.
    """

    def column_cdf(column: jax.Array) -> jax.Array:
        ends = _column_ends(scenario, column)
        tails = _column_tails(scenario, column, ends, t[:, column])
        return jnp.where(tails.below <= _SMALL_SIDE, tails.below, 1.0 - tails.above)

    return lax.map(column_cdf, jnp.arange(t.shape[-1])).T


# repr=False keeps the base class's repr, which names the modes
@struct.dataclass(repr=False)
class EmpiricalBetaConditionalMetalogCopula(ConditionalMetalogCopula):
    """An empirical beta model conditioned on a scenario.

    Built by ``EmpiricalBetaMetalogCopula.condition``, never directly. Given
    the conditions, the copula is still a mixture over the data's rows, with
    new row weights: row i's weight is 1/n times its beta densities at the
    ``EQUAL`` values times its beta masses on the ``INTERVAL`` intervals, and
    each non-``EQUAL`` variable keeps row i's Beta(R_ij, n + 1 - R_ij),
    truncated to its interval if it has one. Every result is a closed form over
    these weights, with no sampling or approximation error beyond floating
    point and a solver's stated residual.

    The cached leaves are computed once, by ``condition``, and never saved;
    loading a saved scenario computes them again. The interval masses come from
    rank-lattice chains on the small side of each bound, given as logits, so
    they keep their relative accuracy deep in either tail.

    Accuracy: while the probability of the ``INTERVAL`` conditions, given the
    ``EQUAL`` ones, is at least 1e-12, conditional quantiles at p from 0.001 to
    0.999 are within a relative 1e-8, and conditional CDFs within 1e-10.
    Outside that range of p a quantile is still finite, inside its interval and
    non-decreasing in p, kept inside the safe range that keeps samples finite
    (widened to take in its interval), with best-effort accuracy. Below 1e-12,
    down to the 1e-300 limit, results stay valid (samples inside their
    intervals, finite densities, CDFs in [0, 1] and non-decreasing) and
    accuracy is best-effort. A condition below 1e-300 is rejected.

    Conditions in the data's tails rest on few rows. The conditional is a
    weighted mixture over the data's rows, and an ``EQUAL`` value or an
    interval far out in the tails leaves weight on only the few rows whose
    ranks lie near it, so its conditionals take the shape of those rows' beta
    distributions: lumpy, and liable to move a good deal when the data are
    resampled. That is the estimator, not a numerical error: the accuracy
    above is measured against the mixture itself. The number of rows a
    scenario rests on is about 1 / sum(w_i^2), with w = exp(``log_weights`` -
    ``log_normalizer``). For example, on 2,000 rows of three equicorrelated
    normals (correlation 0.5), ``EQUAL`` at one variable's median leaves
    about 79 rows, and ``EQUAL`` at its 0.999 quantile with a second variable
    in its top 10% about 3.5.

    ``rvs`` uses the model's streams, with either PRNG: the row choice draws
    the stream of the parent's ``row_stream_id``, now over the conditional row
    weights, and each ``FREE`` or ``INTERVAL`` variable the stream of its own
    ID (the HDR ``variable`` coordinate, draw i at trial ``trial + i``, or the
    jax.random key folded with the ID). No sample depends on an ``EQUAL``
    variable's stream or ID: its stream is computed, because the modes are
    traced, and then not used. Adding or reordering variables changes no
    stream. The samples themselves aren't promised under a reordering: the row
    weights are summed over the variables in column order, so a rounding
    difference can move a row choice.

    ``ConditionalMetalogCopula`` says how a scenario can be differentiated.
    A derivative of ``cdf`` in the marginals' coefficients runs 2 d forward
    passes more than the d of one in the values, since the ends of the
    intervals move with the coefficients. A derivative of
    ``log_interval_probability`` isn't promised.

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
            rows' masses on k's interval sum to 1 for an ``INTERVAL`` variable,
            and the weights themselves sum to 1 otherwise. About 42 MB at
            n_pad = 131,072 and d = 20.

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

        Sampling with the HDR generator: variable 0 stays above its median,
        and trial 2 gives the draws after the first from trial 1:

        >>> from metalog_jax.base import MetalogRandomVariableParameters
        >>> from metalog_jax.utils import HDRPRNGParameters
        >>> def hdr(trial):
        ...     prng_params = HDRPRNGParameters(trial=trial, entity=3)
        ...     return MetalogRandomVariableParameters(prng_params=prng_params, size=4)
        >>> samples = scenario.rvs(hdr(1))
        >>> samples.shape, bool(jnp.all(samples[:, 0] > 0.0))
        ((4, 2), True)
        >>> bool(jnp.allclose(scenario.rvs(hdr(2))[:3], samples[1:], rtol=1e-12))
        True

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

        The density of the non-``EQUAL`` uniforms given the conditions is sum_i
        w_i^EQ prod_(non-EQUAL j) f_ij(u_j) / Z, with w_i^EQ row i's weight
        given the ``EQUAL`` values, f_ij the density of Beta(R_ij,
        n + 1 - R_ij), and Z = exp(``log_normalizer``). The numerator is the
        model's copula density with the ``EQUAL`` columns set to their values'
        logits, capped to +-``_LogitScale.BOUND`` as the weights' are, so it
        runs through the model's own kernel: the query tile of
        ``_Blocks.QUERY`` points against row tiles of ``_Blocks.ROW`` rows with
        an online logsumexp, whose working memory grows with neither the query
        count nor n. Every pattern of modes runs the same code: with every mode
        ``FREE``, Z is 1 and the result is the model's copula log density; with
        every mode ``EQUAL``, the numerator is Z, and the density of no
        variables is exactly 1, so the mask of non-``EQUAL`` variables, empty
        there, sets the result to exactly 0 rather than log Z - log Z's
        rounding. The base class masks the points outside the intervals and
        supports.

        The model's kernel runs through ``_differentiable_kernel``, so its
        derivative in the logits, the ``EQUAL`` values' among them, is a
        Jacobian of d forward passes, which reverse mode can run.

        Args:
            t: The (T, d) finite logits; the ``EQUAL`` columns are ignored.

        Returns:
            jax.Array: The (T,) conditional copula log densities.
        """
        bound = _LogitScale.BOUND.value
        equal = self.modes == ConditionMode.EQUAL
        values = jnp.clip(jnp.where(equal, self.lower_logit, 0.0), -bound, bound)
        full = jnp.where(equal, values, t)
        log_copula = _differentiable_kernel(
            _copula_log_density_kernel, self.parent, full
        )
        return jnp.where(jnp.any(~equal), log_copula - self.log_normalizer, 0.0)

    def _conditional_cdf_logits(self, t: jax.Array) -> jax.Array:
        """Return each variable's conditional CDF at one tile of logits.

        Variable k's CDF is G_k(u) = sum_i w_ik mass_i(lower_k, u], with w_ik
        row i's weight without k's own interval mass and the masses those of
        Beta(R_ik, n + 1 - R_ik); a variable that isn't ``INTERVAL`` has the
        whole line for its interval. Rows with equal ranks share a lattice
        point, so each sum runs over k's rank lattice: the stored cumulative
        weight below one window, plus the window's chain dotted with the
        window's weights. The interval's ends cost one window each per
        variable, and each query one window per variable. The masses below and
        above u come from whichever end keeps the cancellation smallest
        (``_conditional_tails``), and the result is G_k where it is at most 1/2
        and 1 minus the mass above u otherwise.

        The variables go through ``lax.map`` one at a time, so the tile holds
        ``_Blocks.CDF_QUERY`` windows, whatever d is. Every pattern of modes
        runs the same code. The base class sets the ``EQUAL`` columns and the
        points outside each interval or support.

        The sums run through ``_differentiable_kernel``: the derivatives in the
        logits and in the interval ends' logits, which move with the marginals'
        coefficients, are Jacobians of forward passes, d and 2 d of them, which
        reverse mode can run.

        Args:
            t: The (T, d) logits, capped to +-``_LogitScale.BOUND``; the
                ``EQUAL`` columns are ignored.

        Returns:
            jax.Array: The (T, d) conditional CDFs.
        """
        return _differentiable_kernel(
            _conditional_cdf_kernel, self, t, fields=_INTERVAL_LOGIT_FIELDS
        )

    def _conditional_ppf_logits(self, p: jax.Array) -> jax.Array:
        """Return each variable's conditional quantile at one tile, as logits.

        Variable k's quantile solves G_k(t) = p on the logit scale by a
        bracketed Newton solve of ``_ConditionalPpf.NEWTON_STEPS`` steps, each
        one evaluation of ``_conditional_cdf_logits``'s sums; the derivative is
        the mixture's density, which the same chain gives. The bracket is k's
        interval inside its clamp (``_conditional_clamp``), so a solution past
        the clamp ends on it, as the base class would clamp it. The start
        bisects the lattice for the component whose cumulative share of the
        conditional mass reaches p, then takes that component's truncated beta
        quantile (``_quantile_start_logits``). Each step takes the first of a
        Halley or Newton step, Illinois false position and bisection that lands
        inside the bracket (``_newton_quantile_logits``).

        Accuracy: while the probability of the ``INTERVAL`` conditions given
        the ``EQUAL`` ones is at least 1e-12, the quantile is within a relative
        1e-8 for p from 0.001 to 0.999. Outside that range of p the result
        stays valid, finite, inside its interval and non-decreasing in p, and
        its accuracy is best-effort.

        The variables go through ``lax.map`` one at a time, as in the CDF.
        The base class maps the logits through each marginal's
        ``_ppf_logit`` and sets the ``EQUAL`` columns to their values.

        Args:
            p: The (T, d) probabilities, in (0, 1).

        Returns:
            jax.Array: The (T, d) logits of the conditional quantiles.
        """
        clamp_low, clamp_high = self._clamp_bounds()
        interval = self.modes == ConditionMode.INTERVAL
        low = jnp.maximum(jnp.where(interval, self.lower_logit, -jnp.inf), clamp_low)
        high = jnp.minimum(jnp.where(interval, self.upper_logit, jnp.inf), clamp_high)

        def column_ppf(column: jax.Array) -> jax.Array:
            ends = _column_ends(self, column)
            probability = p[:, column]
            return _newton_quantile_logits(
                lambda t: _column_tails(self, column, ends, t),
                probability,
                _quantile_start_logits(self, column, ends, probability),
                (low[column], high[column]),
            )

        return lax.map(column_ppf, jnp.arange(p.shape[-1])).T

    def _conditional_marginal_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return each variable's own conditional log density, on the copula scale.

        Variable k's density given every condition is the derivative of its
        conditional CDF: the mixture sum_j W_kj f_j(u) over k's rank lattice,
        with f_j the density of Beta(a_j, n + 1 - a_j), a_j = 1 + j/2, and W_kj
        the weight at lattice point j, the difference of the cached
        ``lattice_weights`` (Segers, Sibuya & Tsukahara 2017, eq. 2.4, with the
        conditional row weights). For an ``INTERVAL`` variable the weights
        leave out k's own interval mass and are scaled so that, times the
        rows' masses on the interval, they sum to 1, so the mixture restricted
        to (lower, upper] is already the truncated density, with no further
        division. The sum runs over the whole lattice as a logsumexp, so a
        weight far from u still counts, however large. A logit at or below an
        ``INTERVAL`` variable's lower end, above its upper end, or infinite
        gives -inf; an ``EQUAL`` variable's column is exactly 0, a finite
        placeholder the caller ignores, since its value is known exactly.

        The work runs in ``_conditional_marginal_log_densities``, compiled, a
        variable at a time and in query tiles of about
        ``_Blocks.MIXTURE_TERMS`` terms. Plotting calls it for a scenario's
        density curves and adds each marginal's log density.

        Args:
            t: The (T, d) copula-scale logits; any may be infinite.

        Returns:
            jax.Array: The (T, d) conditional log densities with respect to u.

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
            >>> scenario = model.condition(
            ...     [ConditionMode.INTERVAL, ConditionMode.EQUAL],
            ...     [0.0, 0.0],
            ...     [jnp.inf, 0.0],
            ... )
            >>> # Above the median: weight 1 on Beta(1, 2) and Beta(2, 1), 2(1 - u) + 2u
            >>> t = jnp.array([[-1.0, 5.0], [0.5, jnp.nan], [2.0, -jnp.inf]])
            >>> jnp.round(
            ...     jnp.exp(scenario._conditional_marginal_logpdf_logits(t)), 12
            ... ).tolist()
            [[0.0, 1.0], [2.0, 1.0], [2.0, 1.0]]

        References:
            Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
            copula. Journal of Multivariate Analysis, 155, 35-51, eq. (2.4).
            https://doi.org/10.1016/j.jmva.2016.11.010
        """
        return _conditional_marginal_log_densities(self, t)

    def _conditional_sample_logits(
        self, rv_params: MetalogRandomVariableParameters
    ) -> jax.Array:
        """Return the copula-scale logits of ``rv_params.size`` samples.

        Each sample picks the first row whose cumulative normalized weight
        exceeds u_row, the row stream's uniform, capped at n - 1: a categorical
        draw over the rows given the conditions. Each non-``EQUAL`` variable k
        then takes its chosen row's beta quantile at u_k, the uniform of its
        own ID's stream: truncated to its interval for ``INTERVAL``
        (``_truncated_beta_quantile_logits``), and plain for ``FREE``, whose
        interval is the whole line. The columns go through ``lax.map`` one at a
        time, as the model's sampler does. ``rvs`` clamps each column as
        ``_conditional_clamp`` says.

        The streams are the model's sampler's: one call of ``_stream_uniforms``
        with the IDs ``variable_ids`` and ``row_stream_id``, HDR or jax.random
        by the type of ``rv_params.prng_params``, and nothing else is random.
        The modes are traced, so that call computes every variable's stream, an
        ``EQUAL`` variable's included. An ``EQUAL`` variable's uniforms are
        then used for nothing that is kept: its column here is its chosen row's
        plain beta quantile at them, which reaches no other column, and ``rvs``
        replaces that column by the value. So no sample depends on an ``EQUAL``
        variable's stream or ID, which is the sense in which it draws nothing.

        Only the uniform streams, not the samples, are guaranteed under a
        reordering of the variables: the row weights sum terms over the
        variables in column order, so a reordering can move a weight by a
        rounding error, and with it, rarely, a row choice.

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the samples.

        Raises:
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
