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

Classes:
    EmpiricalBetaMetalogCopula: Metalog marginals joined by the empirical beta copula.
    _RowTile: One fixed-size tile of a model's padded rows (private).

Functions:
    _is_json_int: Whether a parsed JSON value is an integer, not a bool (private).
    _is_json_number: Whether a parsed JSON value is a number, not a bool (private).
    _check_saved_ranks_shape: Check saved ranks are num_rows rows of d numbers (private).
    _validate_ranks: Check that unpadded ranks are average ranks (private).
    _log_beta_norm: Each row's sum of betaln(R, n + 1 - R) over its columns (private).
    _fold_row_tiles: Fold a step over fixed-size tiles of a model's rows (private).
    _logsumexp_update: One step of an online logsumexp over row tiles (private).
    _beta_quantile_logits: One variable's beta quantiles as logits (private).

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
from typing import Any, NamedTuple

import chex
import jax
import jax.numpy as jnp
from flax import struct
from jax import lax
from jax.typing import ArrayLike

from metalog_jax.base.core import MetalogBase
from metalog_jax.base.parameters import MetalogRandomVariableParameters
from metalog_jax.copula._lattice import (
    _log_beta,
    beta_cdf_window,
    gather_ranks,
    lattice_log_norm,
)
from metalog_jax.copula._ranks import pad_rows, padded_row_count
from metalog_jax.copula._special import betaincinv
from metalog_jax.copula.base import (
    MetalogCopula,
    _check_json_keys,
    _stream_uniforms,
    _validate_stream_ids,
)
from metalog_jax.copula.enums import CopulaFamily, DependenceEstimator, _Blocks
from metalog_jax.utils import assert_condition

# The number of dimensions of the (n, d) ranks matrix
_RANKS_NDIM = 2

# The keys of the saved parameters block (contracts/json-format.md)
_PARAMETER_KEYS = ("num_rows", "ranks", "row_stream_id")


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
    column: tuple[jax.Array, jax.Array], num_rows: jax.Array
) -> jax.Array:
    """Return one variable's Beta(R, n + 1 - R) quantiles at u, as logits.

    The two-sided ``betaincinv`` gives x and 1 - x, each to full relative
    precision, so the logit log(x) - log(1 - x) keeps its precision in both
    tails. q = 1 - u is exact where it is the smaller of u and q, as
    ``betaincinv`` asks: u is at least 1/2 there, so the subtraction is exact.

    Args:
        column: The variable's (size,) ranks R of the chosen rows and its
            (size,) uniforms u.
        num_rows: The true row count n.

    Returns:
        jax.Array: The (size,) logits.

    Example:
        >>> import jax.numpy as jnp
        >>> # Beta(1, 2) has median 1 - 1/sqrt(2), whose logit is -asinh(1)
        >>> column = (jnp.array([1.0, 2.0]), jnp.array([0.5, 0.5]))
        >>> [round(float(t), 12) for t in _beta_quantile_logits(column, 2)]
        [-0.88137358702, 0.88137358702]
    """
    ranks, uniforms = column
    x, one_minus_x = betaincinv(ranks, num_rows + 1.0 - ranks, uniforms, 1.0 - uniforms)
    return jnp.log(x) - jnp.log(one_minus_x)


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
        columns = (self.ranks[rows].T, uniforms[:, :-1].T)
        logits = lax.map(lambda column: _beta_quantile_logits(column, n), columns)
        return logits.T
