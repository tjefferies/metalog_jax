# Copyright: Travis Jefferies 2026
"""The certificate gives a vector the same report alone and in any batch (FR-045).

``fit``, ``fit_spt_metalog``, the loaders and ``fit_copula`` certify one vector at a
time, while ``fit_grid`` and the Feasible solver certify a batch under
``jax.vmap``. The certificate's sign tests read values within a few ulps of their
zero band, so a report that changed in its last bits with the batch could flip a
verdict: ``fit_grid`` could then mark a fit feasible that ``fit`` refuses (P-F7).

Every field of the report (verdict, tail verdicts, roots, slopes, modes) must be
bit-identical for a vector certified alone, alone under an outer ``jax.jit``, and
as one row of a batch of 1, 7 or 64 under ``jax.vmap`` with and without
``jax.jit``. The vectors are ``REPRO``, which once read infeasible alone and
feasible in a batch of one, generic vectors, and vectors next to the verdict
boundary, where the slope at a root of ``M''`` sits on the zero band.
"""

from collections.abc import Callable
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from metalog_jax.feasibility import (
    Engine,
    FeasibilityReport,
    TermOrder,
    check_feasibility,
    get_engine,
)

# An 8-term Metalog 2.0 vector whose slope at its lowest root of M'' is on the
# zero band: it once read infeasible alone and feasible in a batch of one
REPRO = (
    -9.032264179569134,
    1.0,
    -0.21785905955030618,
    -2.9775968305918057,
    0.4116857777049264,
    -1.3489095611812447,
    2.4608069174791307,
    -0.2285138609714829,
)
REPRO_ENGINE = (8, TermOrder.METALOG_2)

# (terms, order) of the engines whose vectors are compared
ENGINES = (
    (5, TermOrder.METALOG_2),
    (8, TermOrder.METALOG_2),
    (9, TermOrder.KEELIN_2016),
)
ENGINE_IDS = [f"{terms}-{order.name}" for terms, order in ENGINES]

# The batch sizes each vector is certified in
BATCH_SIZES = (1, 7, 64)

# Generic vectors per engine, and base vectors moved to the verdict boundary
GENERIC = 16
BOUNDARY_BASES = 8

# Steps of the bisection on a2, enough to close [-BRACKET, BRACKET] to one ulp
BISECTION_STEPS = 80
BRACKET = 1e3

# Ulps on each side of the boundary at which a moved vector is also certified
BOUNDARY_ULPS = 2


def _generic(rng: np.random.Generator, terms: int, count: int) -> np.ndarray:
    """Coefficient vectors on both sides of the feasibility boundary.

    Args:
        rng: Random generator.
        terms: Number of terms.
        count: Number of vectors.

    Returns:
        Array of shape (count, terms), with a2 = 1 and the other terms scaled
        by a spread drawn over three decades, 0.01 to 10.
    """
    spread = 10.0 ** rng.uniform(-2, 1, (count, 1))
    a = spread * rng.uniform(-1, 1, (count, terms))
    a[:, 0] = rng.uniform(-10, 10, count)
    a[:, 1] = 1.0
    return a


def _batched(engine: Engine) -> Callable[[jnp.ndarray], FeasibilityReport]:
    """Jitted certificate of every row of a batch."""
    return jax.jit(jax.vmap(lambda row: check_feasibility(engine, row)))


def _moved_to_boundary(engine: Engine, base: np.ndarray) -> np.ndarray:
    """Move a2 of each vector to where the verdict changes, and the ulps around it.

    Raising a2, the coefficient of logit(y), raises ``M'`` everywhere, so the
    verdict changes once along a2. Bisection closes the bracket to adjacent
    floats; a vector that fails there only by a tail is dropped, so the boundary
    of each one kept is a slope on the zero band at a root of ``M''``.

    Args:
        engine: Engine for the coefficient layout.
        base: Vectors, shape (n, terms).

    Returns:
        The kept vectors at ``BOUNDARY_ULPS`` ulps on each side of the boundary,
        shape (m, terms).
    """
    certify = _batched(engine)
    lo = np.full(len(base), -BRACKET)
    hi = np.full(len(base), BRACKET)
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        feasible = np.asarray(certify(jnp.asarray(_with_a2(base, mid))).feasible)
        lo, hi = np.where(feasible, lo, mid), np.where(feasible, mid, hi)
    below = certify(jnp.asarray(_with_a2(base, lo)))
    interior = np.asarray(below.tail_feasible_zero & below.tail_feasible_one)
    moved = []
    for offset in range(-BOUNDARY_ULPS, BOUNDARY_ULPS + 1):
        a2 = hi[interior]
        step = np.inf if offset > 0 else -np.inf
        for _ in range(abs(offset)):
            a2 = np.nextafter(a2, step)
        moved.append(_with_a2(base[interior], a2))
    return np.concatenate(moved)


def _with_a2(a: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """Return a copy of ``a`` with its second column set to ``a2``."""
    out = a.copy()
    out[:, 1] = a2
    return out


@cache
def _boundary_vectors(terms: int, order: TermOrder) -> np.ndarray:
    """Vectors next to the verdict boundary of one engine (see _moved_to_boundary).

    Args:
        terms: Number of terms.
        order: Basis ordering.

    Returns:
        Array of shape (n, terms).
    """
    rng = np.random.default_rng(terms + 1)
    base = _generic(rng, terms, BOUNDARY_BASES)
    return _moved_to_boundary(get_engine(terms, order), base)


@cache
def _vectors(terms: int, order: TermOrder) -> np.ndarray:
    """Every vector compared for one engine: generic ones and boundary ones.

    Args:
        terms: Number of terms.
        order: Basis ordering.

    Returns:
        Array of shape (n, terms), with ``REPRO`` first for its engine.
    """
    parts = [
        _generic(np.random.default_rng(terms), terms, GENERIC),
        _boundary_vectors(terms, order),
    ]
    if (terms, order) == REPRO_ENGINE:
        parts.insert(0, np.array([REPRO]))
    return np.concatenate(parts)


def _rows(report: FeasibilityReport) -> list[tuple[bytes, ...]]:
    """Each row of a batched report as the bytes of its fields, for exact comparison.

    Args:
        report: A report with a leading batch axis.

    Returns:
        One tuple per row, holding the bytes of each field of the report.
    """
    fields = [np.asarray(leaf) for leaf in jax.tree.leaves(report)]
    return [tuple(f[i].tobytes() for f in fields) for i in range(fields[0].shape[0])]


def _alone(engine: Engine, vectors: np.ndarray, certify=check_feasibility) -> list:
    """The report of each vector certified alone, as the bytes of its fields."""
    reports = [certify(engine, jnp.asarray(v)) for v in vectors]
    return [
        tuple(np.asarray(leaf).tobytes() for leaf in jax.tree.leaves(r))
        for r in reports
    ]


def _in_batches(certify, vectors: np.ndarray, size: int) -> list:
    """Each vector's report certified in batches of ``size``, padded by repetition.

    Args:
        certify: The batched certificate.
        vectors: Vectors, shape (n, terms).
        size: Batch size.

    Returns:
        The report of each vector, as the bytes of its fields, in order.
    """
    count = len(vectors)
    padded = -(-count // size) * size
    rows = np.concatenate([vectors, np.repeat(vectors[:1], padded - count, axis=0)])
    out = []
    for start in range(0, padded, size):
        out.extend(_rows(certify(jnp.asarray(rows[start : start + size]))))
    return out[:count]


def _differing(vectors: np.ndarray, expected: list, got: list) -> list[str]:
    """Name each vector whose report differs, with its coefficients in hex."""
    return [
        "[" + ", ".join(float(c).hex() for c in v) + "]"
        for v, e, g in zip(vectors, expected, got, strict=True)
        if e != g
    ]


class TestBatchInvariance:
    """A vector's report is bit-identical alone and in any batch."""

    def test_repro_reads_the_same_alone_and_in_a_batch_of_one(self):
        """REPRO's verdict alone is its verdict in a batch of one."""
        engine = get_engine(*REPRO_ENGINE)
        a = jnp.asarray(REPRO)
        alone = check_feasibility(engine, a)
        batch = jax.vmap(lambda v: check_feasibility(engine, v))(a[None])
        assert bool(alone.feasible) == bool(batch.feasible[0])
        assert _rows(batch) == _alone(engine, np.array([REPRO]))

    @pytest.mark.parametrize(("terms", "order"), ENGINES, ids=ENGINE_IDS)
    def test_alone_under_jit(self, terms, order):
        """An outer jax.jit doesn't change a vector's report."""
        engine = get_engine(terms, order)
        vectors = _vectors(terms, order)
        expected = _alone(engine, vectors)
        jitted = jax.jit(check_feasibility, static_argnames=("engine",))
        got = _alone(engine, vectors, certify=jitted)
        assert not _differing(vectors, expected, got)

    @pytest.mark.parametrize("jit", [False, True], ids=["vmap", "jit-vmap"])
    @pytest.mark.parametrize("size", BATCH_SIZES)
    @pytest.mark.parametrize(("terms", "order"), ENGINES, ids=ENGINE_IDS)
    def test_batch_matches_alone(self, terms, order, size, jit):
        """Every row of a batch, under vmap or jit of vmap, is its report alone."""
        engine = get_engine(terms, order)
        vectors = _vectors(terms, order)
        certify = jax.vmap(lambda row: check_feasibility(engine, row))
        certify = jax.jit(certify) if jit else certify
        got = _in_batches(certify, vectors, size)
        differing = _differing(vectors, _alone(engine, vectors), got)
        assert not differing, f"{len(differing)} of {len(vectors)}: {differing[:3]}"

    @pytest.mark.parametrize(("terms", "order"), ENGINES, ids=ENGINE_IDS)
    def test_boundary_vectors_on_both_sides(self, terms, order):
        """The boundary vectors hold both verdicts, so they test the zero band."""
        boundary = _boundary_vectors(terms, order)
        feasible = np.asarray(_batched(get_engine(terms, order))(boundary).feasible)
        assert feasible.any()
        assert not feasible.all()
