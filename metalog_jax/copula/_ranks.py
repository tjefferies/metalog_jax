# Copyright: Travis Jefferies 2026
"""Average ranks and exact Kendall tau-b over padded rows.

Both copula families fit from the data's ranks: the empirical beta copula from
each column's average ranks, and the Student-t copula from the matrix of
pairwise Kendall tau-b. The data are padded to a power-of-two row count n_pad,
which is static, while the true row count n is traced, so every n in one
power-of-two band runs through one compiled function. Real rows come first, and
the kernels ignore the padded rows whatever they hold: padded rows sort after
every real row and are left out of every count.

Tau-b is computed exactly in O(n log n) per pair of columns with Knight's
algorithm (Knight 1966), vectorized for fixed shapes: the rows are sorted by
(x, y), the discordant pairs are the strict inversions of the y sequence, and
those are counted by a most-significant-bit-first radix pass, one bit level at
a time, with cumulative sums and one scatter per level. Every count is an exact
int64, so only the final square root and division round.

Functions:
    padded_row_count: The static padded row count for a number of rows.
    pad_rows: Pad a data matrix to the padded row count, with a row mask.
    average_ranks: Each column's average ranks over the real rows.
    kendall_tau_b: The matrix of exact Kendall tau-b over the real rows.

See Also:
    metalog_jax.copula.enums: ``_RankPadding`` and ``_Blocks``, the sizes used here.
    scipy.stats.rankdata: The reference for the average ranks.
    scipy.stats.kendalltau: The reference for tau-b.

References:
    Kendall, M. G. (1945). The treatment of ties in ranking problems.
    Biometrika, 33(3), 239-251. https://doi.org/10.1093/biomet/33.3.239
    Knight, W. R. (1966). A computer method for calculating Kendall's tau with
    ungrouped data. Journal of the American Statistical Association, 61(314),
    436-439. https://doi.org/10.1080/01621459.1966.10480879
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.typing import ArrayLike

from metalog_jax.copula.enums import _Blocks, _RankPadding


def padded_row_count(num_rows: int) -> int:
    """Return the static padded row count n_pad for ``num_rows`` rows.

    n_pad is the next power of two at or above max(n, ``_RankPadding.MIN_ROWS``),
    so row counts in one power-of-two band share one compiled shape.

    Args:
        num_rows: The true row count n, a plain Python integer.

    Returns:
        The padded row count, a plain Python integer.

    Example:
        >>> from metalog_jax.copula._ranks import padded_row_count
        >>> padded_row_count(10), padded_row_count(100), padded_row_count(128)
        (64, 128, 128)

    References:
        research.md R5: ranks, padding and a traced row count.
    """
    rows = max(num_rows, _RankPadding.MIN_ROWS.value)
    return 1 << (rows - 1).bit_length()


def pad_rows(data: ArrayLike, num_padded_rows: int) -> tuple[jax.Array, jax.Array]:
    """Pad an (n, d) data matrix with zero rows to (n_pad, d), real rows first.

    Args:
        data: The (n, d) data matrix.
        num_padded_rows: The padded row count n_pad, at least n, from
            ``padded_row_count``.

    Returns:
        The (n_pad, d) float64 padded matrix, whose first n rows are ``data``
        unchanged, and the (n_pad,) boolean mask that is True on those rows.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._ranks import pad_rows
        >>> padded, mask = pad_rows(jnp.array([[1.0], [2.0]]), 4)
        >>> padded.ravel().tolist(), mask.tolist()
        ([1.0, 2.0, 0.0, 0.0], [True, True, False, False])

    References:
        research.md R5: ranks, padding and a traced row count.
    """
    data = jnp.asarray(data, dtype=jnp.float64)
    num_rows = data.shape[0]
    padded = jnp.pad(data, ((0, num_padded_rows - num_rows), (0, 0)))
    return padded, jnp.arange(num_padded_rows) < num_rows


def _run_bounds(is_run_start: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return, for each element of a sorted array, the first and last index of its run.

    Args:
        is_run_start: (N,) booleans, True where a run of equal elements starts;
            element 0 is always a start.

    Returns:
        The (N,) int64 index of the first and of the last element of each
        element's run.
    """
    position = jnp.arange(is_run_start.shape[0], dtype=jnp.int64)
    is_run_end = jnp.append(is_run_start[1:], True)
    start = lax.cummax(jnp.where(is_run_start, position, 0))
    end = lax.cummin(jnp.where(is_run_end, position, position[-1]), reverse=True)
    return start, end


def _differs_from_previous(*keys: jax.Array) -> jax.Array:
    """Return True where any key differs from the element before; True at index 0.

    Args:
        *keys: (N,) sorted arrays that together order the elements.

    Returns:
        The (N,) booleans that mark the start of each run of equal keys.
    """
    differs = [key[1:] != key[:-1] for key in keys]
    return jnp.concatenate([jnp.array([True]), jnp.any(jnp.stack(differs), axis=0)])


def _sorted_column(
    column: jax.Array, num_rows: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort one padded column with its real rows first, and find its tied runs.

    Args:
        column: The (n_pad,) padded column.
        num_rows: The traced true row count n.

    Returns:
        The (n_pad,) sorting permutation, whether each sorted element is a padded
        row, and the first and last sorted index of each sorted element's run.
        Padded rows form their own run after every real row.
    """
    position = jnp.arange(column.shape[0], dtype=jnp.int64)
    is_padded = (position >= num_rows).astype(jnp.int64)
    padded_sorted, values_sorted, order = lax.sort(
        (is_padded, column, position), num_keys=2, is_stable=True
    )
    start, end = _run_bounds(_differs_from_previous(padded_sorted, values_sorted))
    return order, padded_sorted == 1, start, end


def average_ranks(padded: ArrayLike, num_rows: ArrayLike) -> jax.Array:
    """Return each column's average ranks over the real rows.

    Tied values share the mean of the ranks they span, so ranks can be halves.
    Average ranks are multiples of 1/2, exact in float64.

    Args:
        padded: The (n_pad, d) padded data, real rows first.
        num_rows: The true row count n; may be traced.

    Returns:
        The (n_pad, d) float64 ranks: 1 to n over the real rows, matching
        ``scipy.stats.rankdata(method="average", axis=0)``, and 0 in the padded
        rows.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._ranks import average_ranks
        >>> padded = jnp.array([[3.0], [1.0], [3.0], [2.0], [9.0]])
        >>> average_ranks(padded, 4).ravel().tolist()
        [3.5, 1.0, 3.5, 2.0, 0.0]

    References:
        Kendall, M. G. (1945). The treatment of ties in ranking problems.
        Biometrika, 33(3), 239-251. https://doi.org/10.1093/biomet/33.3.239
    """
    padded = jnp.asarray(padded, dtype=jnp.float64)
    num_rows = jnp.asarray(num_rows, dtype=jnp.int64)

    def column_ranks(column: jax.Array) -> jax.Array:
        order, is_padded, start, end = _sorted_column(column, num_rows)
        ranks = jnp.where(is_padded, 0.0, (start + end + 2) / 2.0)
        return jnp.zeros_like(column).at[order].set(ranks, unique_indices=True)

    return jax.vmap(column_ranks, in_axes=1, out_axes=1)(padded)


def _dense_ranks_and_ties(
    column: jax.Array, num_rows: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return a column's dense integer ranks and its number of tied row pairs.

    Args:
        column: The (n_pad,) padded column.
        num_rows: The traced true row count n.

    Returns:
        The (n_pad,) int64 dense ranks, 0 to (distinct values - 1) over the real
        rows and n_pad - 1, above every real rank, in the padded rows; and the
        int64 number of pairs of real rows tied in this column.
    """
    order, is_padded, start, end = _sorted_column(column, num_rows)
    last_rank = column.shape[0] - 1
    dense = jnp.where(
        is_padded, last_rank, jnp.cumsum(start == jnp.arange(start.size)) - 1
    )
    ranks = jnp.zeros_like(order).at[order].set(dense, unique_indices=True)
    # Each element of a run of length t adds t - 1, so the run adds t(t - 1),
    # twice its number of tied pairs.
    ties = jnp.sum(jnp.where(is_padded, 0, end - start)) // 2
    return ranks, ties


# The radix pass runs on int32 positions and values, which halves its memory
# traffic against int64: n_pad stays far below 2**31 rows. Counts are int64.
_INDEX_DTYPE = jnp.int32

_LevelCarry = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


def _count_level(carry: _LevelCarry, bit: jax.Array) -> tuple[_LevelCarry, None]:
    """Count one bit level's inversions, then stably partition by that bit.

    The sequence is grouped by its bits above ``bit``, each group contiguous and
    holding its elements in their original order. Within a group, every pair
    with an earlier 1 and a later 0 in this bit is an inversion counted at no
    other level. Each group is then stably partitioned, zeros first, so the next
    level sees groups that share one more bit; the new groups' starts and sizes
    follow from the partition, so they are carried rather than searched for.

    Args:
        carry: The (N,) int32 sequence, each element's group start and group
            size, and the int64 inversions counted so far.
        bit: The bit level, counted from the least significant bit.

    Returns:
        The partitioned carry with the updated count, and None.
    """
    sequence, start, size, inversions = carry
    position = jnp.arange(sequence.shape[0], dtype=_INDEX_DTYPE)
    is_one = jnp.right_shift(sequence, bit) & 1
    ones_before = jnp.cumsum(is_one, dtype=_INDEX_DTYPE) - is_one
    ones_before_start = ones_before[start]
    ones_before_in_group = ones_before - ones_before_start
    zeros_found = jnp.where(is_one == 0, ones_before_in_group, 0)
    inversions += jnp.sum(zeros_found, dtype=jnp.int64)
    end = start + size - 1
    group_ones = ones_before[end] + is_one[end] - ones_before_start
    group_zeros = size - group_ones
    target = start + jnp.where(
        is_one == 1,
        group_zeros + ones_before_in_group,
        position - start - ones_before_in_group,
    )
    new_start = jnp.where(is_one == 1, start + group_zeros, start)
    new_size = jnp.where(is_one == 1, group_ones, group_zeros)

    def move(values: jax.Array) -> jax.Array:
        return jnp.zeros_like(values).at[target].set(values, unique_indices=True)

    return (move(sequence), move(new_start), move(new_size), inversions), None


def _strict_inversions(sequence: jax.Array) -> jax.Array:
    """Return the number of pairs i < j with sequence[i] > sequence[j].

    Args:
        sequence: The (N,) integer values in [0, N), N a power of two.

    Returns:
        The int64 number of strict inversions.
    """
    num_values = sequence.shape[0]
    num_bits = num_values.bit_length() - 1
    carry = (
        sequence.astype(_INDEX_DTYPE),
        jnp.zeros(num_values, dtype=_INDEX_DTYPE),
        jnp.full(num_values, num_values, dtype=_INDEX_DTYPE),
        jnp.zeros((), dtype=jnp.int64),
    )
    bits = jnp.arange(num_bits - 1, -1, -1, dtype=_INDEX_DTYPE)
    (*_, inversions), _ = lax.scan(_count_level, carry, bits)
    return inversions


def _pair_tau_b(
    x_ranks: jax.Array,
    y_ranks: jax.Array,
    x_ties: jax.Array,
    y_ties: jax.Array,
    num_rows: jax.Array,
) -> jax.Array:
    """Return the exact tau-b of one pair of columns from their dense ranks.

    Args:
        x_ranks: The (n_pad,) int64 dense ranks of the first column.
        y_ranks: The (n_pad,) int64 dense ranks of the second column.
        x_ties: The number of pairs of real rows tied in the first column.
        y_ties: The number of pairs of real rows tied in the second column.
        num_rows: The traced true row count n.

    Returns:
        The float64 tau-b over the real rows.
    """
    num_padded_rows = x_ranks.shape[0]
    # n_pad is a power of two and every dense rank is below it, so one int64
    # key sorts by (x, y); padded rows hold the largest key and sort last.
    keys = jnp.sort(x_ranks * num_padded_rows + y_ranks)
    discordant = _strict_inversions(keys & (num_padded_rows - 1))
    start, end = _run_bounds(_differs_from_previous(keys))
    is_real = jnp.arange(num_padded_rows) < num_rows
    both_ties = jnp.sum(jnp.where(is_real, end - start, 0)) // 2
    all_pairs = num_rows * (num_rows - 1) // 2
    concordant = all_pairs - x_ties - y_ties + both_ties - discordant
    numerator = (concordant - discordant).astype(jnp.float64)
    x_untied = (all_pairs - x_ties).astype(jnp.float64)
    y_untied = (all_pairs - y_ties).astype(jnp.float64)
    return numerator / jnp.sqrt(x_untied) / jnp.sqrt(y_untied)


def _pair_blocks(num_columns: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the column pairs i < j, padded to whole blocks, and their count.

    Args:
        num_columns: The number of columns d.

    Returns:
        The first and second column of each pair, as (blocks, block size)
        integer arrays padded with the pair (0, 0), and the number of real
        pairs d(d - 1)/2.
    """
    first, second = np.triu_indices(num_columns, k=1)
    num_pairs = first.size
    block = min(_Blocks.TAU_PAIRS.value, max(num_pairs, 1))
    num_blocks = -(-num_pairs // block)
    padding = num_blocks * block - num_pairs
    first = np.pad(first, (0, padding)).reshape(num_blocks, block)
    second = np.pad(second, (0, padding)).reshape(num_blocks, block)
    return first, second, num_pairs


@jax.jit
def _block_taus(
    ranks: jax.Array,
    ties: jax.Array,
    num_rows: jax.Array,
    first: jax.Array,
    second: jax.Array,
) -> jax.Array:
    """Return the tau-b of every pair of columns, one block of pairs at a time.

    The function is compiled once per shape and kept, so a call with new
    values compiles nothing. ``lax.map`` compiles the function it is given
    each time it is given a new one, and a function defined inside an eager
    caller is a new one on every call.

    Args:
        ranks: The (d, n_pad) int64 dense ranks of the columns.
        ties: The (d,) int64 number of pairs of real rows tied in each column.
        num_rows: The traced true row count n.
        first: The (blocks, block size) first column of each pair.
        second: The (blocks, block size) second column of each pair.

    Returns:
        The (blocks, block size) float64 tau-b of the pairs.
    """

    def block_tau(pairs: tuple[jax.Array, jax.Array]) -> jax.Array:
        i, j = pairs
        return jax.vmap(_pair_tau_b, in_axes=(0, 0, 0, 0, None))(
            ranks[i], ranks[j], ties[i], ties[j], num_rows
        )

    return lax.map(block_tau, (first, second))


def kendall_tau_b(padded: ArrayLike, num_rows: ArrayLike) -> jax.Array:
    """Return the (d, d) matrix of exact Kendall tau-b over the real rows.

    tau-b = (n_c - n_d) / sqrt((n_0 - n_1)(n_0 - n_2)), with n_0 the number of
    row pairs, n_1 and n_2 the pairs tied in each column, n_c the concordant and
    n_d the discordant pairs. n_d comes from Knight's O(n log n) inversion count;
    the counts are exact int64. Each pair of columns is computed once and
    mirrored, ``_Blocks.TAU_PAIRS`` pairs at a time, and the diagonal is 1.

    Args:
        padded: The (n_pad, d) padded data, real rows first; n_pad is a power
            of two, as ``padded_row_count`` gives.
        num_rows: The true row count n; may be traced.

    Returns:
        The (d, d) float64 tau-b matrix, exactly symmetric with a unit diagonal.
        A constant column gives NaN in its row and column, off the diagonal.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._ranks import (
        ...     kendall_tau_b,
        ...     pad_rows,
        ...     padded_row_count,
        ... )
        >>> data = jnp.array([[1.0, 1.0], [2.0, 3.0], [3.0, 2.0], [4.0, 4.0]])
        >>> padded, _ = pad_rows(data, padded_row_count(4))
        >>> kendall_tau_b(padded, 4).round(6).tolist()
        [[1.0, 0.666667], [0.666667, 1.0]]

    References:
        Kendall, M. G. (1945). The treatment of ties in ranking problems.
        Biometrika, 33(3), 239-251. https://doi.org/10.1093/biomet/33.3.239
        Knight, W. R. (1966). A computer method for calculating Kendall's tau
        with ungrouped data. Journal of the American Statistical Association,
        61(314), 436-439. https://doi.org/10.1080/01621459.1966.10480879
    """
    padded = jnp.asarray(padded, dtype=jnp.float64)
    num_rows = jnp.asarray(num_rows, dtype=jnp.int64)
    num_columns = padded.shape[1]
    ranks, ties = jax.vmap(_dense_ranks_and_ties, in_axes=(1, None))(padded, num_rows)
    first, second, num_pairs = _pair_blocks(num_columns)
    tau = _block_taus(ranks, ties, num_rows, first, second).ravel()[:num_pairs]
    rows, columns = np.triu_indices(num_columns, k=1)
    return jnp.eye(num_columns).at[rows, columns].set(tau).at[columns, rows].set(tau)
