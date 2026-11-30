"""Turning groups of values into fit inputs: fixed shapes, then quantiles, on the device.

Every batch the fitter sees has one of a few fixed shapes, so that each compiles
once:

- **Dense variables:** each chunk's (location, month) groups are cut into rows of
  exactly ``batch_groups``, padded with filler rows, each ``slots`` wide (31 days, or
  744 hours).
- **Ragged variables:** groups are bucketed by their value count, into widths that
  are powers of two from MIN_WIDTH up. A bucket's batches have
  ``value_budget // width`` rows, at least one, so a very large group is a batch of
  its own.

``prepare`` then works on the device: it counts each group's values and distinct
values, records why a group can't be fit, dequantizes the values, swaps unfit and
filler rows for a fixed valid row (so NaN never reaches the fitter), and summarizes
each row by its quantiles at DEFAULT_Y. It also says which term counts each group
has enough distinct values for.
"""

import enum
from collections.abc import Iterator
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from metalog_jax.utils import DEFAULT_Y

# The narrowest ragged bucket, so that small groups share one shape
MIN_WIDTH = 32
# Filler rows' group ID: not a real group
PADDING = -1


class Skip(enum.IntEnum):
    """Why a group isn't fit; FITTED if it is."""

    FITTED = 0
    TOO_FEW_VALUES = 1
    TOO_FEW_DISTINCT = 2
    PADDING = 3


class Rows(NamedTuple):
    """A fixed-shape batch of groups on the host, before ``prepare``.

    Attributes:
        values: float32 (B, S), NaN-padded.
        group_id: int64 (B,), each row's stable group ID, PADDING for filler rows.
        location: int64 (B,), each row's location (-1 for filler).
        month: int64 (B,), each row's month index (-1 for filler).
        raw_count: int32 (B,), each row's values before the read filter.
        rows: How many rows are real groups; the rest are filler.
    """

    values: np.ndarray
    group_id: np.ndarray
    location: np.ndarray
    month: np.ndarray
    raw_count: np.ndarray
    rows: int


class Prepared(NamedTuple):
    """``prepare``'s output, on the device.

    Attributes:
        x: float64 (B, len(DEFAULT_Y)), each row's quantiles at DEFAULT_Y.
        n: int32 (B,), each group's values.
        distinct: int32 (B,), each group's distinct values, before dequantization.
        at_floor: int32 (B,), values within half a step of the variable's floor.
        skip: int32 (B,), a Skip.
        eligible: bool (B, T), the term counts each group has enough distinct
            values for.
    """

    x: jax.Array
    n: jax.Array
    distinct: jax.Array
    at_floor: jax.Array
    skip: jax.Array
    eligible: jax.Array


def group_ids(
    variable_code: int, location: np.ndarray, month: np.ndarray
) -> np.ndarray:
    """A stable ID per group: the variable, location and month packed into an int64.

    The month takes 16 bits and the location 32, so IDs don't collide in any store.

    Args:
        variable_code: The variable's code in its dataset (0-255).
        location: Each group's location.
        month: Each group's month index.

    Returns:
        np.ndarray: int64 IDs.
    """
    location = np.asarray(location, dtype=np.int64)
    month = np.asarray(month, dtype=np.int64)
    return (np.int64(variable_code) << 48) | (location << 16) | month


def pad_rows(rows: Rows, size: int) -> Rows:
    """Pad a batch to exactly ``size`` rows with filler.

    Args:
        rows: A batch with at most ``size`` rows.
        size: The batch shape's row count.

    Returns:
        Rows: The batch, with ``rows`` unchanged.

    Raises:
        ValueError: If the batch already has more than ``size`` rows.
    """
    have = rows.values.shape[0]
    if have > size:
        raise ValueError(f"{have} rows don't fit a batch of {size}")
    extra = size - have
    if not extra:
        return rows
    return Rows(
        values=np.concatenate(
            [rows.values, np.full((extra, rows.values.shape[1]), np.nan, np.float32)]
        ),
        group_id=np.concatenate([rows.group_id, np.full(extra, PADDING, np.int64)]),
        location=np.concatenate([rows.location, np.full(extra, -1, np.int64)]),
        month=np.concatenate([rows.month, np.full(extra, -1, np.int64)]),
        raw_count=np.concatenate([rows.raw_count, np.zeros(extra, np.int32)]),
        rows=rows.rows,
    )


def dense_rows(
    values: np.ndarray,
    raw_counts: np.ndarray,
    first_location: int,
    variable_code: int,
    batch_groups: int,
) -> Iterator[Rows]:
    """A dense batch's groups as fixed-shape rows, leaving out empty location-months.

    A location-month with no values at all (before the read filter) isn't a group:
    a station's months outside its record, say. It's left out here, so it costs
    nothing to fit. One whose values the read filter removed (a dry month) is kept,
    and counted as too short, so the share of values on the bound is right.

    Args:
        values: float32 (L, M, S) from a DenseBatch.
        raw_counts: int32 (L, M) from the same batch.
        first_location: The batch's first location.
        variable_code: The variable's code, for group IDs.
        batch_groups: Rows per batch.

    Yields:
        Rows: Batches of ``batch_groups`` rows, in (location, month) order; the
        last is padded.
    """
    n_loc, n_month, slots = values.shape
    present = np.flatnonzero(raw_counts.reshape(-1) > 0)
    flat = values.reshape(n_loc * n_month, slots)[present]
    location = (present // n_month).astype(np.int64) + first_location
    month = (present % n_month).astype(np.int64)
    ids = group_ids(variable_code, location, month)
    counts = raw_counts.reshape(-1)[present].astype(np.int32)
    for start in range(0, len(present), batch_groups):
        stop = min(start + batch_groups, len(present))
        rows = Rows(
            flat[start:stop],
            ids[start:stop],
            location[start:stop],
            month[start:stop],
            counts[start:stop],
            stop - start,
        )
        yield pad_rows(rows, batch_groups)


def width_bucket(count: int) -> int:
    """The width a ragged group of ``count`` values is padded to.

    Args:
        count: The group's values.

    Returns:
        int: The next power of two at or above ``count``, and at least MIN_WIDTH.
    """
    return max(MIN_WIDTH, 1 << max(0, int(count) - 1).bit_length())


def bucket_rows(width: int, value_budget: int) -> int:
    """Rows per batch for a ragged bucket: as many as the value budget allows, at least 1."""
    return max(1, value_budget // width)


def ragged_rows(
    values: np.ndarray,
    offsets: np.ndarray,
    location: np.ndarray,
    month: np.ndarray,
    raw_counts: np.ndarray,
    variable_code: int,
    value_budget: int,
) -> Iterator[tuple[int, Rows]]:
    """A ragged batch's groups as fixed-shape rows, bucketed by width.

    Args:
        values: float32, the groups' values one after another.
        offsets: int64, CSR offsets into ``values``.
        location: int64, each group's location.
        month: int64, each group's month index.
        raw_counts: int32, each group's values before the read filter.
        variable_code: The variable's code, for group IDs.
        value_budget: Values per batch, which sets each bucket's rows.

    Yields:
        tuple: Each bucket's width and a padded batch of its groups. Within a
        bucket, groups stay in (location, month) order.
    """
    sizes = np.diff(offsets)
    widths = np.array([width_bucket(n) for n in sizes], dtype=np.int64)
    ids = group_ids(variable_code, location, month)
    for width in np.unique(widths):
        members = np.flatnonzero(widths == width)
        per_batch = bucket_rows(int(width), value_budget)
        for start in range(0, len(members), per_batch):
            chosen = members[start : start + per_batch]
            block = np.full((len(chosen), int(width)), np.nan, np.float32)
            for row, g in enumerate(chosen):
                block[row, : sizes[g]] = values[offsets[g] : offsets[g + 1]]
            rows = Rows(
                block,
                ids[chosen],
                location[chosen],
                month[chosen],
                raw_counts[chosen].astype(np.int32),
                len(chosen),
            )
            yield int(width), pad_rows(rows, per_batch)


class Settings(NamedTuple):
    """A variable's preparation settings, static under jit.

    Attributes:
        lower: The lower bound, or None.
        upper: The upper bound, or None.
        resolution: The values' step (δ); noise is uniform within ±δ/2.
        floor: A point-mass value to count, or None.
        min_count: The fewest values a fit group needs.
        min_distinct: The fewest distinct values a fit group needs.
        distinct_per_term: Distinct values needed per term for a term count.
        term_counts: The term counts, ascending.
        seed: The noise seed.
    """

    lower: float | None
    upper: float | None
    resolution: float
    floor: float | None
    min_count: int
    min_distinct: int
    distinct_per_term: int
    term_counts: tuple[int, ...]
    seed: int


def settings_for(variable, plan) -> Settings:
    """A variable's Settings, from its VariablePlan and the run's Plan."""
    return Settings(
        lower=variable.lower_bound if variable.lower_bounded else None,
        upper=variable.upper_bound if variable.upper_bounded else None,
        resolution=variable.resolution,
        floor=variable.floor,
        min_count=variable.min_count,
        min_distinct=plan.min_distinct,
        distinct_per_term=plan.distinct_per_term,
        term_counts=plan.term_counts,
        seed=plan.seed,
    )


def _dummy_row(slots: int, settings: Settings) -> jax.Array:
    """A fixed row strictly inside the variable's bounds, for rows that aren't fit."""
    if settings.lower is not None and settings.upper is not None:
        span = settings.upper - settings.lower
        return settings.lower + span * jnp.linspace(0.25, 0.75, slots)
    if settings.lower is not None:
        return settings.lower + 1.0 + jnp.linspace(0.0, 1.0, slots)
    if settings.upper is not None:
        return settings.upper - 2.0 + jnp.linspace(0.0, 1.0, slots)
    return jnp.linspace(0.0, 1.0, slots)


def dummy_quantiles(settings: Settings) -> jax.Array:
    """The fixed row's quantiles at DEFAULT_Y: what an unfit row is fit as.

    Args:
        settings: The variable's Settings, for its bounds.

    Returns:
        jax.Array: float64 (len(DEFAULT_Y),).
    """
    y = jnp.asarray(DEFAULT_Y)
    return jnp.quantile(_dummy_row(len(DEFAULT_Y), settings).astype(jnp.float64), y)


def _noise(group_id: jax.Array, slots: int, seed: int) -> jax.Array:
    """Uniform noise in [-1/2, 1/2) for one group, keyed by its ID alone."""
    key = jax.random.key(seed)
    key = jax.random.fold_in(key, (group_id >> 32).astype(jnp.uint32))
    key = jax.random.fold_in(key, (group_id & 0xFFFFFFFF).astype(jnp.uint32))
    return jax.random.uniform(key, (slots,), dtype=jnp.float64) - 0.5


@partial(jax.jit, static_argnames="settings")
def prepare(values: jax.Array, group_id: jax.Array, settings: Settings) -> Prepared:
    """Count, check, dequantize and summarize a batch of groups.

    Args:
        values: float32 (B, S), NaN where there's no value.
        group_id: int64 (B,), PADDING for filler rows.
        settings: The variable's Settings.

    Returns:
        Prepared: Quantiles at DEFAULT_Y for every row (a fixed row where a group
        isn't fit), with each group's counts, skip reason and eligible term counts.
    """
    v = values.astype(jnp.float64)
    valid = jnp.isfinite(v)
    n = valid.sum(axis=1).astype(jnp.int32)
    # Distinct values: changes between consecutive sorted values (NaN sorts last)
    ordered = jnp.sort(v, axis=1)
    pairs = valid.sum(axis=1)[:, None] > jnp.arange(1, v.shape[1])[None, :]
    changes = (jnp.diff(ordered, axis=1) > 0) & pairs
    distinct = jnp.where(n > 0, 1 + changes.sum(axis=1), 0).astype(jnp.int32)
    if settings.floor is None:
        at_floor = jnp.zeros_like(n)
    else:
        near = jnp.abs(v - settings.floor) <= settings.resolution / 2
        at_floor = (near & valid).sum(axis=1).astype(jnp.int32)
    skip = jnp.where(
        group_id == PADDING,
        Skip.PADDING,
        jnp.where(
            n < settings.min_count,
            Skip.TOO_FEW_VALUES,
            jnp.where(
                distinct < settings.min_distinct, Skip.TOO_FEW_DISTINCT, Skip.FITTED
            ),
        ),
    ).astype(jnp.int32)
    noise = (
        jax.vmap(lambda g: _noise(g, v.shape[1], settings.seed))(group_id)
        * settings.resolution
    )
    if settings.lower is not None:
        noise = jnp.maximum(noise, -(v - settings.lower) / 2)
    if settings.upper is not None:
        noise = jnp.minimum(noise, (settings.upper - v) / 2)
    fitted = (skip == Skip.FITTED)[:, None]
    dummy = _dummy_row(v.shape[1], settings)[None, :]
    rows = jnp.where(fitted, jnp.where(valid, v + noise, jnp.nan), dummy)
    x = jnp.nanquantile(rows, jnp.asarray(DEFAULT_Y), axis=1).T
    terms = jnp.asarray(settings.term_counts)
    eligible = distinct[:, None] >= settings.distinct_per_term * terms[None, :]
    # A row that isn't fit still needs one eligible term count, so selection is defined
    eligible = eligible.at[:, 0].set(eligible[:, 0] | ~fitted[:, 0])
    return Prepared(x, n, distinct, at_floor, skip, eligible)
