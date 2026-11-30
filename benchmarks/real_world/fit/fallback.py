"""Fitting a batch: the library's OLS-first, Feasible-fallback grid, then per-group selection.

``fit_grid`` with ``MetalogFitMethod.Feasible`` and a ``num_terms`` grid fits every
group at every term count by OLS first, keeps each fit that's already feasible, and
runs the exchange method only on the rest. Its ``iterations`` are 0 where the OLS
fit was kept. So every fit it returns is a valid distribution, and a fit "used the
fallback" exactly when its iterations are above 0.

Each group then keeps its lowest-KS fit among the term counts it has enough distinct
values for. That's a masked argmin per row: ``find_best_config`` picks one
configuration across a whole array, so it can't choose per group.

If the solver can't certify some fit, the grid raises for the whole batch. The
failing groups are then found by bisection, refitting with the others swapped for a
fixed row, so the batch keeps its shape and nothing compiles again. They're
reported as not certified, and the batch is fit without them.
"""

import enum
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from metalog_jax.grid_search import fit_grid
from metalog_jax.utils import DEFAULT_Y

from .prepare import Prepared, Skip

# Coefficients are stored zero-padded to the largest term count
METHOD_OLS, METHOD_FALLBACK = 0, 1


class Certification(enum.IntEnum):
    """An extra skip reason, after Skip's: the solver couldn't certify a fit."""

    NOT_CERTIFIED = len(Skip)


class Fits(NamedTuple):
    """One batch's chosen fits, on the host, one row per input row.

    Attributes:
        num_terms: int32 (B,), the chosen term count.
        method: uint8 (B,), METHOD_OLS or METHOD_FALLBACK.
        coefficients: float64 (B, max terms), zero-padded past ``num_terms``.
        ks: float64 (B,), the chosen fit's KS distance at DEFAULT_Y.
        ks_by_terms: float64 (B, T), the KS at every term count.
        ols_feasible: bool (B, T), the term counts whose OLS fit was kept.
        iterations: int32 (B, T), the exchange iterations at every term count.
        skip: int32 (B,), a Skip, or Certification.NOT_CERTIFIED.
    """

    num_terms: np.ndarray
    method: np.ndarray
    coefficients: np.ndarray
    ks: np.ndarray
    ks_by_terms: np.ndarray
    ols_feasible: np.ndarray
    iterations: np.ndarray
    skip: np.ndarray


def _grid(x: jax.Array, params, term_counts: tuple[int, ...]):
    """The Feasible grid on a batch.

    y is broadcast to x's shape: with a 1-D y and a batched x, the Feasible grid
    can't index y's rows.
    """
    y = jnp.broadcast_to(jnp.asarray(DEFAULT_Y, dtype=x.dtype), x.shape)
    return fit_grid(x, y, params, num_terms=list(term_counts), on_infeasible="flag")


@jax.jit
def _select(
    ks: jax.Array,
    eligible: jax.Array,
    iterations: jax.Array,
    a: jax.Array,
    terms: jax.Array,
):
    """Each row's lowest-KS eligible term count, and that fit's values."""
    best = jnp.argmin(jnp.where(eligible, ks, jnp.inf), axis=1)
    rows = jnp.arange(ks.shape[0])
    return terms[best], iterations[rows, best], a[rows, best], ks[rows, best]


def _without(x: jax.Array, rows: np.ndarray, dummy: jax.Array) -> jax.Array:
    """The batch, with the given rows swapped for the fixed row."""
    mask = np.zeros(x.shape[0], dtype=bool)
    mask[rows] = True
    return jnp.where(jnp.asarray(mask)[:, None], dummy[None, :], x)


def _uncertified(
    x: jax.Array, candidates: np.ndarray, others: np.ndarray, dummy: jax.Array, fit
) -> list[int]:
    """The rows among ``candidates`` whose fits can't be certified, by bisection.

    Every call keeps x's shape: rows outside the half being tested, and rows
    already found, are swapped for the fixed row.
    """
    try:
        fit(_without(x, others, dummy))
        return []
    except checkify.JaxRuntimeError:
        if len(candidates) == 1:
            return [int(candidates[0])]
    half = len(candidates) // 2
    left, right = candidates[:half], candidates[half:]
    found = _uncertified(x, left, np.concatenate([others, right]), dummy, fit)
    return found + _uncertified(
        x,
        right,
        np.concatenate([others, left, np.array(found, dtype=np.int64)]),
        dummy,
        fit,
    )


def fit_batch(
    prepared: Prepared, params, term_counts: tuple[int, ...], dummy_x: jax.Array
) -> Fits:
    """Fit a prepared batch and choose each group's fit.

    Args:
        prepared: The batch, from ``prepare``.
        params: The variable's MetalogParameters (Feasible).
        term_counts: The grid's term counts.
        dummy_x: The fixed row's quantiles, from ``prepare.dummy_quantiles``.

    Returns:
        Fits: One row per input row. Rows that weren't fit (skipped, filler, or not
        certified) still have values, from the fixed row, and their ``skip`` says why.
    """
    x, skip = prepared.x, np.asarray(prepared.skip).copy()

    def fit(batch: jax.Array):
        result = _grid(batch, params, term_counts)
        jax.block_until_ready(result.ks_dist)
        return result

    try:
        result = fit(x)
    except checkify.JaxRuntimeError:
        fitted = np.flatnonzero(skip == Skip.FITTED)
        bad = _uncertified(x, fitted, np.flatnonzero(skip != Skip.FITTED), dummy_x, fit)
        skip[bad] = Certification.NOT_CERTIFIED
        x = _without(x, np.array(bad, dtype=np.int64), dummy_x)
        result = fit(x)
    terms = jnp.asarray(term_counts)
    iterations = result.iterations.astype(jnp.int32)
    chosen, chosen_iterations, a, ks = _select(
        result.ks_dist, prepared.eligible, iterations, result.metalog.a, terms
    )
    return Fits(
        num_terms=np.asarray(chosen, dtype=np.int32),
        method=np.where(
            np.asarray(chosen_iterations) > 0, METHOD_FALLBACK, METHOD_OLS
        ).astype(np.uint8),
        coefficients=np.asarray(a, dtype=np.float64),
        ks=np.asarray(ks, dtype=np.float64),
        ks_by_terms=np.asarray(result.ks_dist, dtype=np.float64),
        ols_feasible=np.asarray(iterations) == 0,
        iterations=np.asarray(iterations),
        skip=skip.astype(np.int32),
    )
