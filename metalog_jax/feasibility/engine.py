# Copyright: Travis Jefferies 2026
"""Static-shape engine for the feasibility algorithms of Baucells et al. (Algorithm 1).

A k-term metalog is written as ``M(y) = mu(x) + s(x) * logit(y)`` with ``x = y - 1/2``.
The engine splits a coefficient vector into the ascending coefficients of ``mu`` and
``s`` and evaluates the scaled derivative levels ``G_j(y) = (y(1-y))^j M^(j)(y)`` in
logit coordinates ``u = logit(y)``, which keeps the tails (y within 1e-300 of 0 or 1)
well conditioned.

Two term orderings are supported:

* ``TermOrder.METALOG_2`` - the Metalog 2.0 ordering of the paper, and
  ``metalog_jax``'s default (``DEFAULT_TERM_ORDER``):
  1, L, xL, x, x^2, x^2 L, x^3 L, x^3, x^4, ...
* ``TermOrder.KEELIN_2016`` - the ordering of Keelin (2016), Definition 1:
  1, L, xL, x, x^2, x^2 L, x^3, x^3 L, ...

They coincide for k <= 6 and differ from the 7th term on (paper, footnote 2).

All loops are over static sizes, so every public function here is ``jit``/``vmap``
compatible.

References:
    Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
    Properties of the Metalog Distribution. Darden Business School Working
    Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
"""

from enum import IntEnum, auto
from functools import cache, partial
from typing import NamedTuple

import chex
import jax
import jax.numpy as jnp

from metalog_jax.feasibility._exact import rational_part_tables

EPS = float(jnp.finfo(jnp.float64).eps)
TINY = 1e-300
LARGEST = float(jnp.finfo(jnp.float64).max)
UMAX = 709.0  # |logit| bracket used by the cascade
BISECTION_STEPS = 200


class TermOrder(IntEnum):
    """Ordering of the metalog basis terms.

    Attributes:
        KEELIN_2016: Ordering of Keelin (2016), Definition 1:
            1, L, xL, x, x^2, x^2 L, x^3, x^3 L, ...
        METALOG_2: Metalog 2.0 ordering of the paper, ``metalog_jax``'s default:
            1, L, xL, x, x^2, x^2 L, x^3 L, x^3, x^4, ...
    """

    KEELIN_2016 = auto()
    METALOG_2 = auto()


# The order every function and MetalogParameters use unless given another. For
# probabilities symmetric about 0.5, its basis matrix has full rank for every k <= n
# (Baucells et al. 2025, Proposition 2); the 2016 order's doesn't, for n = k in
# {7, 11, 15, ...}.
DEFAULT_TERM_ORDER = TermOrder.METALOG_2


def term_layout(num_terms: int, order: TermOrder) -> tuple[list[int], list[int]]:
    """Coefficient indices of the mu- and s-polynomials, sorted by power of (y - 1/2).

    Args:
        num_terms: Number of metalog terms k.
        order: Basis ordering.

    Returns:
        ``(mu_idx, s_idx)`` where ``a[mu_idx[p]]`` multiplies ``x^p`` and
        ``a[s_idx[p]]`` multiplies ``x^p * logit(y)``.
    """
    mu, s = [], []
    base = [("mu", 0), ("s", 0), ("s", 1), ("mu", 1)]
    for j in range(1, num_terms + 1):
        if order == TermOrder.METALOG_2:
            kind, power = ("mu" if j % 4 <= 1 else "s"), (j - 1) // 2
        elif j <= 4:
            kind, power = base[j - 1]
        else:
            kind, power = ("mu" if j % 2 == 1 else "s"), (j - 1) // 2
        (mu if kind == "mu" else s).append((power, j - 1))
    return [ix for _, ix in sorted(mu)], [ix for _, ix in sorted(s)]


@cache
def term_basis(num_terms: int, order: TermOrder) -> tuple[tuple[int, bool], ...]:
    """Each term's basis function, in coefficient order: the one basis definition.

    The design matrix, the quantile function, its derivative and the display all
    build their terms from this, so a term order is defined only in term_layout.

    Args:
        num_terms: Number of metalog terms k.
        order: Basis ordering.

    Returns:
        A tuple whose j-th entry ``(p, has_logit)`` says that ``a[j]`` multiplies
        ``(y - 1/2)^p``, times ``logit(y)`` if ``has_logit``.
    """
    mu_idx, s_idx = term_layout(num_terms, order)
    basis = [(0, False)] * num_terms
    for has_logit, indices in ((False, mu_idx), (True, s_idx)):
        for p, ix in enumerate(indices):
            basis[ix] = (p, has_logit)
    return tuple(basis)


def convert_term_order(
    a: chex.Array, source: TermOrder, target: TermOrder
) -> chex.Array:
    """Rewrite metalog coefficients from one term order in another.

    The orders agree for up to 6 terms. For other k outside {7, 11, 15, ...}, they
    hold the same basis functions in a different order, so the reordered
    coefficients give the same quantile function. For k in {7, 11, 15, ...}, the
    k-th term differs (x^p in one order and x^p L in the other, with x = y - 1/2 and
    L = logit(y)), so no reordering gives the same function.

    Args:
        a: Coefficients in the ``source`` order, shape (..., k). A batch is
            reordered along its last axis.
        source: The order of ``a``.
        target: The order to write the coefficients in.

    Returns:
        The coefficients in the ``target`` order, the same shape as ``a``.

    Raises:
        ValueError: If ``source`` or ``target`` isn't a TermOrder, or the two
            orders hold different functions at k terms.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.feasibility import TermOrder, convert_term_order
        >>> a = jnp.arange(1.0, 9.0)  # 8 terms in the 2016 order: ..., x^3, x^3 L
        >>> convert_term_order(a, TermOrder.KEELIN_2016, TermOrder.METALOG_2)
        Array([1., 2., 3., 4., 5., 6., 8., 7.], dtype=float64)
    """
    for name, order in (("source", source), ("target", target)):
        if not isinstance(order, TermOrder):
            raise ValueError(f"{name} must be a TermOrder, got {order!r}")
    a = jnp.asarray(a)
    num_terms = a.shape[-1]
    source_basis = term_basis(num_terms, source)
    target_basis = term_basis(num_terms, target)
    if set(source_basis) != set(target_basis):
        raise ValueError(
            f"{num_terms}-term coefficients can't be converted from {source.name} "
            f"to {target.name}: at {num_terms} terms (7, 11, 15, ...), the two "
            "orders' last terms are different functions. Refit the data with "
            f"term_order=TermOrder.{target.name} instead."
        )
    permutation = [source_basis.index(basis) for basis in target_basis]
    return a[..., jnp.asarray(permutation, dtype=int)]


def _rounded(product: chex.Array) -> chex.Array:
    """Return ``product``, rounded to float64 before anything is added to it.

    The compiler may turn a product and the sum it goes into into one fused
    multiply-add, which doesn't round the product. Whether it does depends on the
    program: on a processor with AVX-512, a vector alone and the same vector in a
    batch of 8 or more got different choices, so their values differed in the last
    bits, enough to flip a verdict within rounding of its zero test. A maximum with
    the most negative float64 changes no finite value, and nothing is fused across
    it. ``jax.lax.optimization_barrier`` does the same, but splits the loop in two.

    Args:
        product: A product that is added to something else.

    Returns:
        ``product``, with ``-inf`` replaced by the most negative float64.
    """
    return jnp.maximum(product, -LARGEST)


def _centered(u: chex.Numeric) -> chex.Numeric:
    """Return ``sigmoid(u) - 1/2`` to full relative precision, without ``tanh``.

    It equals ``tanh(u / 2) / 2``, but XLA's ``tanh`` gives a value alone and in a
    batch different last bits on a processor with AVX-512 (see :func:`_rounded`);
    its ``exp`` and ``log`` don't. With ``w = exp(-|u|)`` the magnitude is
    ``(1 - w) / (1 + w) / 2``. Near ``u = 0``, where ``1 - w`` cancels, the factor
    ``|u| / -log(w)`` cancels the rounding error of ``w``.

    Args:
        u: Logit of the probability.

    Returns:
        ``sigmoid(u) - 1/2``, within 2 ulps.
    """
    size = jnp.abs(u)
    w = jnp.exp(-size)
    inside = (w > TINY) & (w < 1.0)  # Elsewhere, 1 - w is |u| or 1 to full precision
    log = -jnp.log(jnp.where(inside, w, TINY))
    drop = jnp.where(inside, (1.0 - w) * size / log, jnp.minimum(size, 1.0))
    return 0.5 * jnp.sign(u) * drop / (1.0 + w)


def _poly_der(c: chex.Array, j: int) -> chex.Array:
    """j-th derivative of ascending coefficients, keeping the length (zero padded)."""
    n = c.shape[0]
    for _ in range(j):
        c = jnp.concatenate([_rounded(c[1:] * jnp.arange(1, n)), jnp.zeros(1)])
    return c


def _horner(
    c: chex.Array, x: chex.Numeric, *, reproducible: bool = False
) -> chex.Numeric:
    """Evaluate ascending coefficients ``c`` at ``x`` by Horner's rule.

    Args:
        c: Ascending polynomial coefficients.
        x: Evaluation point.
        reproducible: Round every product before it is added (see
            :func:`_rounded`), so the value is the same alone and in any batch.
            At ``x = +-1/2`` the products are exact and it changes nothing.

    Returns:
        ``c[0] + c[1] * x + c[2] * x**2 + ...``.
    """
    n = c.shape[0]
    keep = _rounded if reproducible else lambda product: product
    return jax.lax.fori_loop(0, n, lambda i, acc: keep(acc * x) + c[n - 1 - i], 0.0 * x)


def _horner_abs(
    c: chex.Array, x: chex.Numeric, *, reproducible: bool = False
) -> chex.Numeric:
    """Return the polynomial magnitude ``sum(|c_i| * |x|^i)`` at ``x``.

    Comparing a value with this magnitude tells whether it is zero up to rounding.

    Args:
        c: Ascending polynomial coefficients.
        x: Evaluation point.
        reproducible: As for :func:`_horner`.

    Returns:
        ``_horner(|c|, |x|)``.
    """
    return _horner(jnp.abs(c), jnp.abs(x), reproducible=reproducible)


def _sum_in_order(terms: chex.Array) -> chex.Array:
    """Sum ``terms`` along their first axis, one term at a time in index order.

    ``jnp.sum`` and ``@`` leave the order of a sum to XLA, which chooses it by the
    shapes in the program: a product of one vector with a matrix compiles to an
    elementwise product and a reduction, while the same product for a batch under
    ``jax.vmap`` stays a matrix product, and the two round differently. A sum
    written out term by term is the same sequence of additions alone and in any
    batch, so the certificate gives a vector the same report either way.

    Args:
        terms: Array whose first axis, of static length at least 1, holds the
            terms.

    Returns:
        ``terms[0] + terms[1] + ...``, added left to right.
    """
    total = terms[0]
    for i in range(1, terms.shape[0]):
        total = total + terms[i]
    return total


def _dot_in_order(
    c: chex.Array, rows: chex.Array, *, reproducible: bool = False
) -> chex.Array:
    """Return ``c @ rows`` for a vector ``c``, summed in index order.

    See :func:`_sum_in_order` for why the order is fixed.

    Args:
        c: Vector of length n (static, at least 1).
        rows: Matrix with n rows.
        reproducible: As for :func:`_horner`.

    Returns:
        ``c[0] * rows[0] + c[1] * rows[1] + ...``, added left to right.
    """
    keep = _rounded if reproducible else lambda product: product
    total = keep(c[0] * rows[0])
    for i in range(1, c.shape[0]):
        total = total + keep(c[i] * rows[i])
    return total


class Engine:
    """Trace-time tables and level evaluators for one ``(num_terms, order)`` pair.

    Engines are hashable by identity and cached by :func:`get_engine`, so they can be
    passed as static arguments to ``jax.jit``.
    """

    def __init__(self, num_terms: int, order: TermOrder = DEFAULT_TERM_ORDER):
        """Build the exact tables for a k-term metalog.

        Args:
            num_terms: Number of metalog terms (>= 2).
            order: Basis ordering.

        Raises:
            ValueError: If ``num_terms`` is less than 2.
        """
        if num_terms < 2:
            raise ValueError("num_terms must be >= 2")
        self.num_terms, self.order = num_terms, order
        self.mu_idx, self.s_idx = term_layout(num_terms, order)
        self.num_mu, self.num_s = len(self.mu_idx), len(self.s_idx)
        # Lemma 4: (y(1-y))^i M^(i) is a polynomial of degree i-1 for i >= max(#mu, #s)
        self.istar = max(self.num_mu, self.num_s, 2)
        self._rational = {
            j: tuple(jnp.array(t) for t in rational_part_tables(j, self.num_s))
            for j in range(1, max(self.istar, 3) + 1)  # level 3 classifies modes
        }

    def split(self, a: chex.Array) -> tuple[chex.Array, chex.Array]:
        """Ascending coefficients ``(mu, s)`` of the location and scale polynomials."""
        return a[jnp.array(self.mu_idx)], a[jnp.array(self.s_idx)]

    def _parts(
        self,
        j: int,
        mu: chex.Array,
        s: chex.Array,
        u: chex.Numeric,
        *,
        reproducible: bool,
    ) -> tuple[chex.Numeric, chex.Numeric, chex.Numeric, chex.Numeric, chex.Numeric]:
        """Return the parts of level ``j`` at ``y = sigmoid(u)``.

        :meth:`level` combines them as ``exp(j * logw) * trans + rat``, and
        :meth:`level_sign` also uses the magnitudes to test for zero.

        Args:
            j: Derivative order of the level ``(y(1-y))^j M^(j)``.
            mu: Ascending coefficients of the location polynomial.
            s: Ascending coefficients of the scale polynomial.
            u: Logit of the probability.
            reproducible: Give the same bits alone and in any batch (see
                :func:`_rounded` and :func:`_centered`).

        Returns:
            Tuple ``(trans, trans_mag, rat, rat_mag, logw)``: the polynomial part
            and its magnitude, the rational part and its magnitude, and
            ``log(y(1-y))``.
        """
        horner = partial(_horner, reproducible=reproducible)
        horner_abs = partial(_horner_abs, reproducible=reproducible)
        dot = partial(_dot_in_order, reproducible=reproducible)
        y, z = jax.nn.sigmoid(u), jax.nn.sigmoid(-u)
        x = _centered(u) if reproducible else 0.5 * jnp.tanh(0.5 * u)
        pm, ps = _poly_der(mu, j), _poly_der(s, j)
        rows_y, rows_z = self._rational[j]
        hy, hz = dot(s, rows_y), dot(s, rows_z)
        # The barrier keeps XLA from rounding this product and the sum below once,
        # as one fused multiply-add (see _rounded)
        scale_part = jax.lax.optimization_barrier(horner(ps, x) * u)
        trans = horner(pm, x) + scale_part
        mag_part = horner_abs(ps, x) * jnp.abs(u)
        trans_mag = horner_abs(pm, x) + (
            _rounded(mag_part) if reproducible else mag_part
        )
        rat = jnp.where(y < 0.5, horner(hy, y), horner(hz, z))
        # Rounding bound of the rational part: |s| @ |rows| keeps the size of the
        # terms that cancel inside s @ rows (y, z >= 0, so Horner is already absolute)
        abs_s = jnp.abs(s)
        my, mz = dot(abs_s, jnp.abs(rows_y)), dot(abs_s, jnp.abs(rows_z))
        rat_mag = jnp.where(y < 0.5, horner(my, y), horner(mz, z))
        logw = -jax.nn.softplus(-u) - jax.nn.softplus(u)  # log(y(1-y)), stable
        return trans, trans_mag, rat, rat_mag, logw

    def level(
        self,
        j: int,
        mu: chex.Array,
        s: chex.Array,
        u: chex.Numeric,
        *,
        reproducible: bool = False,
    ) -> chex.Numeric:
        """Value of ``G_j = (y(1-y))^j M^(j)(y)`` at ``y = sigmoid(u)``.

        ``G_1(y) = y(1-y) M'(y)`` is the paper's feasibility function; its limits at
        ``u = -inf, +inf`` are ``s(0)`` and ``s(1)``.

        Args:
            j: Derivative order of the level.
            mu: Ascending coefficients of the location polynomial.
            s: Ascending coefficients of the scale polynomial.
            u: Logit of the probability.
            reproducible: Give the same bits alone and in any batch, as the
                certificate promises (see :func:`_rounded`). The densities and
                fits, which promise agreement within rounding, leave it off.

        Returns:
            ``G_j`` at ``sigmoid(u)``.
        """
        trans, _, rat, _, logw = self._parts(j, mu, s, u, reproducible=reproducible)
        value = jnp.exp(j * logw) * trans
        return (_rounded(value) if reproducible else value) + rat

    def level_sign(
        self,
        j: int,
        mu: chex.Array,
        s: chex.Array,
        u: chex.Numeric,
        kappa: float = 64.0,
    ):
        """Sign of ``M^(j)`` at ``sigmoid(u)`` with a running-error zero test.

        Both parts are rescaled by their joint log-magnitude before combining, so
        the sign is exact up to rounding even when ``(y(1-y))^j`` underflows.
        Returns 0 where the value is indistinguishable from zero (e.g. levels that
        vanish identically). The sign is the same alone and in any batch: every
        product is rounded before it is added (see :func:`_rounded`).
        """
        trans, trans_mag, rat, rat_mag, logw = self._parts(
            j, mu, s, u, reproducible=True
        )
        log_factor = _rounded(j * logw)
        lp = log_factor + jnp.log(jnp.maximum(trans_mag, TINY))
        lr = jnp.log(jnp.maximum(rat_mag, TINY))
        c = jnp.maximum(lp, lr)
        fp, fr = jnp.exp(log_factor - c), jnp.exp(-c)
        v = _rounded(trans * fp) + _rounded(rat * fr)
        mag = _rounded(trans_mag * fp) + _rounded(rat_mag * fr)
        dead = (mag <= 0) | (jnp.abs(v) <= kappa * EPS * mag)
        return jnp.where(dead, 0.0, jnp.sign(v))

    def tail_sign(
        self, j: int, mu: chex.Array, s: chex.Array, at_one: bool
    ) -> chex.Numeric:
        """Lemma 2: sign of ``lim M^(j)`` as y -> 0 (``at_one=False``) or y -> 1.

        The first of ``s(edge), s'(edge), ..., s^(j)(edge)`` that is not zero sets
        the sign, and ``mu^(j)(edge)`` sets it when all of them are. ``s(edge)``
        counts as zero only within its own rounding error, the test the tail
        verdict of Proposition 5 makes (``analysis.tail_feasibility``), so the
        cascade and the tail verdict agree on whether ``s`` vanishes at the edge.
        The other terms count as zero within the rounding of all the coefficients.

        Args:
            j: Derivative order of the level ``(y(1-y))^j M^(j)``.
            mu: Ascending coefficients of the location polynomial.
            s: Ascending coefficients of the scale polynomial.
            at_one: True for the limit y -> 1, False for y -> 0.

        Returns:
            1.0 or -1.0, or 0.0 when every term is zero.
        """
        pt = 0.5 if at_one else -0.5
        width = 64 * EPS
        tol = width * (_sum_in_order(jnp.abs(s)) + _sum_in_order(jnp.abs(mu)) + TINY)
        edge_tol = width * _horner_abs(s, pt)  # s(edge)'s own rounding error
        sign, found = 0.0, False
        for m in range(0, j + 1):  # first non-vanishing s^(m) at the edge dominates
            v = _horner(_poly_der(s, m), pt)
            fac = 1.0 if at_one else (-1.0) ** (j + 1 - m)
            nz = jnp.abs(v) > (edge_tol if m == 0 else tol)
            sign = jnp.where(found | ~nz, sign, jnp.sign(fac * v))
            found = found | nz
        muj = _horner(_poly_der(mu, j), pt)
        return jnp.where(found, sign, jnp.where(jnp.abs(muj) > tol, jnp.sign(muj), 0.0))


@cache
def _cached_engine(num_terms: int, order: TermOrder) -> Engine:
    """Build and cache the engine for a resolved ``(num_terms, order)`` pair."""
    # Build the tables eagerly even when first called inside jit, so the cache
    # never holds tracers
    with jax.ensure_compile_time_eval():
        return Engine(num_terms, order)


def get_engine(num_terms: int, order: TermOrder = DEFAULT_TERM_ORDER) -> Engine:
    """Cached :class:`Engine` (stable identity keeps ``jit`` caches warm).

    The arguments are resolved before the lookup, so ``get_engine(k)`` and
    ``get_engine(k, DEFAULT_TERM_ORDER)`` return the same engine.

    Args:
        num_terms: Number of metalog terms (>= 2).
        order: Basis ordering.

    Returns:
        Engine: The one engine for ``(num_terms, order)``.
    """
    return _cached_engine(int(num_terms), TermOrder(order))


# get_engine was a functools.cache function, so keep its cache_clear
get_engine.cache_clear = _cached_engine.cache_clear


# ----------------------------------------------------------------------------------
# Algorithm 1: air-tight roots of M'' through the derivative cascade
# ----------------------------------------------------------------------------------
class _PolyLevel:
    """Adapter exposing the top polynomial levels ``p^(m)`` through the level interface."""

    def __init__(self, cy: chex.Array, cz: chex.Array, m: int) -> None:
        """Store a polynomial in the y and 1-y bases with its derivative order.

        Args:
            cy: Ascending coefficients in ``y``.
            cz: Ascending coefficients in ``z = 1 - y``.
            m: Order of the derivative ``p^(m)`` this level evaluates.
        """
        self.cy, self.cz, self.m = cy, cz, m

    def level_sign(
        self,
        j: int,
        mu: chex.Array,
        s: chex.Array,
        u: chex.Numeric,
        kappa: float = 64.0,
    ) -> chex.Numeric:
        """Return the sign of ``p^(m)`` at ``sigmoid(u)``, 0 within rounding.

        Args:
            j: Unused; matches :meth:`Engine.level_sign`.
            mu: Unused; matches :meth:`Engine.level_sign`.
            s: Unused; matches :meth:`Engine.level_sign`.
            u: Logit of the probability.
            kappa: Zero-test tolerance, in multiples of machine epsilon times the
                value's magnitude.

        Returns:
            1.0 or -1.0, or 0.0 when the value is zero up to rounding.
        """
        y, z = jax.nn.sigmoid(u), jax.nn.sigmoid(-u)
        py, pz = (
            _poly_der(self.cy, self.m),
            _poly_der(self.cz, self.m) * (-1.0) ** self.m,
        )
        horner = partial(_horner, reproducible=True)
        horner_abs = partial(_horner_abs, reproducible=True)
        v = jnp.where(y < 0.5, horner(py, y), horner(pz, z))
        mag = jnp.where(y < 0.5, horner_abs(py, y), horner_abs(pz, z))
        return jnp.where(
            (mag <= 0) | (jnp.abs(v) <= kappa * EPS * mag), 0.0, jnp.sign(v)
        )

    def tail_sign(
        self, j: int, mu: chex.Array, s: chex.Array, at_one: bool
    ) -> chex.Numeric:
        """Return the sign of ``p^(m)`` in the limit y -> 1 or y -> 0.

        Args:
            j: Unused; matches :meth:`Engine.tail_sign`.
            mu: Unused; matches :meth:`Engine.tail_sign`.
            s: Unused; matches :meth:`Engine.tail_sign`.
            at_one: True for the limit y -> 1, False for y -> 0.

        Returns:
            Sign of the lowest-order coefficient that is nonzero beyond rounding,
            or 0.0 if there is none.
        """
        c = _poly_der(self.cz if at_one else self.cy, self.m) * (
            ((-1.0) ** self.m) if at_one else 1.0
        )
        tol = 64 * EPS * _sum_in_order(jnp.abs(c)) + TINY
        nz = jnp.abs(c) > tol
        return jnp.where(jnp.any(nz), jnp.sign(c[jnp.argmax(nz)]), 0.0)


# A level of the cascade: one of the scaled derivatives G_j, or a top polynomial level
_Level = Engine | _PolyLevel


class _Edges(NamedTuple):
    """How one cascade level brackets its two edge intervals.

    Attributes:
        sign_zero: The level's sign for the bracket end at y = 0.
        sign_one: The level's sign for the bracket end at y = 1.
        open_zero: The level's own value at y = 0 is zero up to rounding, so its
            sign is unresolved on a stretch next to that edge.
        open_one: The same at y = 1.
    """

    sign_zero: chex.Numeric
    sign_one: chex.Numeric
    open_zero: chex.Array
    open_one: chex.Array


def _limit_edges(lv: _Level, j: int | None, mu: chex.Array, s: chex.Array) -> _Edges:
    """Lemma 2 limit signs at both edges, for a level resolved up to each edge.

    Args:
        lv: The level: an :class:`Engine` or a :class:`_PolyLevel`.
        j: The level's derivative order, passed through to ``lv``.
        mu: Ascending coefficients of the location polynomial.
        s: Ascending coefficients of the scale polynomial.

    Returns:
        The two limit signs, with neither edge open.
    """
    closed = jnp.array(False)
    return _Edges(
        lv.tail_sign(j, mu, s, False), lv.tail_sign(j, mu, s, True), closed, closed
    )


def _level_edges(engine: Engine, j: int, mu: chex.Array, s: chex.Array) -> _Edges:
    """Edge signs of the level ``G_j``, which may be unresolved next to an edge.

    ``G_j`` at an edge is ``+-(j-1)! s(edge)``. Where ``s(edge)`` is zero (an edge
    zero) or within rounding of it, the rounding bound of ``G_j`` does not shrink
    as ``G_j`` does, so its sign is unresolved on a stretch next to the edge,
    reaching logit -40 in the six-term example. Each edge's sign is then the
    level's own value at the edge when that is resolved, which keeps the bracket
    consistent with every value the level resolves, and otherwise the limit sign
    of Lemma 2, with the edge marked open for :func:`_bisect`.

    Args:
        engine: Engine for the coefficient layout.
        j: Derivative order of the level.
        mu: Ascending coefficients of the location polynomial.
        s: Ascending coefficients of the scale polynomial.

    Returns:
        The level's signs at both edges, and which edges are open.
    """
    own_zero = engine.level_sign(j, mu, s, -UMAX)
    own_one = engine.level_sign(j, mu, s, UMAX)
    limits = _limit_edges(engine, j, mu, s)
    return _Edges(
        jnp.where(own_zero != 0, own_zero, limits.sign_zero),
        jnp.where(own_one != 0, own_one, limits.sign_one),
        own_zero == 0,
        own_one == 0,
    )


def _poly_edges(
    engine: Engine, poly: _PolyLevel, mu: chex.Array, s: chex.Array
) -> _Edges:
    """Edge signs of a top polynomial level ``p^(m)``, with neither edge open.

    The polynomial itself (``m = 0``) is the level ``G_i`` (Lemma 4), whose value
    at an edge is ``+-(i-1)! s(edge)``. Its edge signs are those of
    :func:`_level_edges` for ``G_i``, so that it agrees with the lower levels and
    the tail verdict on whether ``s(edge)`` is zero; the coefficient tests of
    :meth:`_PolyLevel.tail_sign` don't see the rounding of ``s(edge)``. The
    derivatives (``m >= 1``) keep their Lemma 2 limit signs. The polynomial's own
    sign test has no unresolved stretch at an edge, so neither edge is open.

    Args:
        engine: Engine for the coefficient layout.
        poly: The polynomial level.
        mu: Ascending coefficients of the location polynomial.
        s: Ascending coefficients of the scale polynomial.

    Returns:
        The level's signs at both edges, with neither edge open.
    """
    limits = _limit_edges(poly, None, mu, s)
    if poly.m > 0:
        return limits
    top = _level_edges(engine, engine.istar, mu, s)
    return limits._replace(sign_zero=top.sign_zero, sign_one=top.sign_one)


def _bisect(
    lv: _Level,
    j: int | None,
    mu: chex.Array,
    s: chex.Array,
    lo: chex.Numeric,
    hi: chex.Numeric,
    sign_lo: chex.Numeric,
    split: chex.Numeric,
) -> chex.Numeric:
    """Bisection in logit space on a sign-changing bracket (exact up to rounding).

    A midpoint whose sign is resolved goes to the end with the same sign. One whose
    sign is unresolved goes to the upper end, unless it lies below ``split``: then
    it belongs to an open edge's unresolved stretch and goes to the lower end (see
    :func:`_cascade_step`).

    Args:
        lv: The level: an :class:`Engine` or a :class:`_PolyLevel`.
        j: The level's derivative order, passed through to ``lv``.
        mu: Ascending coefficients of the location polynomial.
        s: Ascending coefficients of the scale polynomial.
        lo: Lower end of the bracket, in logit.
        hi: Upper end of the bracket, in logit.
        sign_lo: The level's sign at the lower end.
        split: Logit below which an unresolved midpoint goes to the lower end;
            ``-inf`` for none.

    Returns:
        The root, in logit.
    """

    def body(_, st):
        a, b = st
        mid = 0.5 * (a + b)
        sign = lv.level_sign(j, mu, s, mid)
        right = (sign == sign_lo) | ((sign == 0.0) & (mid < split))
        return jnp.where(right, mid, a), jnp.where(right, b, mid)

    a, b = jax.lax.fori_loop(0, BISECTION_STEPS, body, (lo, hi))
    return 0.5 * (a + b)


def _zero_splits(
    edges: _Edges, lo: chex.Array, hi: chex.Array, last: chex.Array
) -> chex.Array:
    """Each interval's ``split`` for :func:`_bisect`: where an open edge's stretch ends.

    Without repair, bisection counts an unresolved midpoint as past the root. Next
    to an open edge at y = 0 that is wrong: the search walks into the edge's
    unresolved stretch and converges on the edge itself (logit -UMAX) instead of
    the root. So in the interval at y = 0, an unresolved midpoint counts on the
    edge's side when that edge is open. In effect the bracket's edge end moves
    inward across the stretch to the first resolved value; when that value has the
    edge's sign, the search ends at the root, and when it already has the other
    sign, the sign changes where rounding cannot tell, and the root is placed at
    the stretch's inner end, the last point where the level is resolved. The
    interval at y = 1 needs no split, because there an unresolved midpoint already
    counts on the edge's side. When one interval spans both edges and both are
    open, the stretches are split at its midpoint.

    Args:
        edges: The level's edge signs and open edges.
        lo: Lower ends of the intervals, in logit.
        hi: Upper ends of the intervals, in logit.
        last: Index of the interval that ends at y = 1.

    Returns:
        One split per interval: ``-inf`` for an interval that needs none.
    """
    idx = jnp.arange(lo.shape[0])
    both_open = (idx == last) & edges.open_one
    split = jnp.where(both_open, 0.5 * (lo + hi), jnp.inf)
    return jnp.where((idx == 0) & edges.open_zero, split, -jnp.inf)


def _cascade_step(
    lv: _Level,
    j: int | None,
    mu: chex.Array,
    s: chex.Array,
    prev_u: chex.Array,
    prev_mask: chex.Array,
    edges: _Edges,
) -> tuple[chex.Array, chex.Array]:
    """Roots of level j from the sorted roots of level j+1 (paper, Algorithm 1 lines 5-12).

    Between consecutive roots of level j+1, level j changes sign at most once, so
    each interval whose ends have opposite signs holds one root, found by
    :func:`_bisect`. The two edge intervals take their edge end's sign from
    ``edges``.

    Args:
        lv: The level: an :class:`Engine` or a :class:`_PolyLevel`.
        j: The level's derivative order, passed through to ``lv``.
        mu: Ascending coefficients of the location polynomial.
        s: Ascending coefficients of the scale polynomial.
        prev_u: Sorted roots of level j+1, in logit, padded with ``UMAX``.
        prev_mask: Which entries of ``prev_u`` are roots.
        edges: The level's signs at the edges, and which edges are open.

    Returns:
        ``(u, mask)``: the roots of level j, sorted and padded, and their mask.
    """
    R = prev_u.shape[0]
    pts = jnp.concatenate(
        [jnp.array([-UMAX]), jnp.where(prev_mask, prev_u, UMAX), jnp.array([UMAX])]
    )
    sg = jax.vmap(lambda uu: lv.level_sign(j, mu, s, uu))(pts[1:-1])
    sg = jnp.concatenate(
        [
            edges.sign_zero[None],
            jnp.where(prev_mask, sg, 0.0),
            edges.sign_one[None],
        ]
    )
    last = jnp.sum(prev_mask)  # the interval ending at the y = 1 edge
    idx = jnp.arange(R + 1)
    lo_s = sg[:-1]
    hi_s = jnp.where(idx == last, sg[-1], sg[1:])
    hi_u = jnp.where(idx == last, UMAX, pts[1:])
    has = (lo_s * hi_s < 0) & (idx <= last)
    splits = _zero_splits(edges, pts[:-1], hi_u, last)
    roots = jax.vmap(lambda a, b, sl, sp: _bisect(lv, j, mu, s, a, b, sl, sp))(
        pts[:-1], hi_u, lo_s, splits
    )
    hits = (
        sg[1:-1] == 0.0
    ) & prev_mask  # a root of level j+1 that is also a root of level j
    cand = jnp.sort(
        jnp.concatenate(
            [jnp.where(has, roots, jnp.inf), jnp.where(hits, prev_u, jnp.inf)]
        )
    )[: R + 1]
    return jnp.where(jnp.isfinite(cand), cand, UMAX), jnp.isfinite(cand)


def inflection_points(engine: Engine, a: chex.Array) -> tuple[chex.Array, chex.Array]:
    """All roots of ``M''`` on (0, 1), i.e. the modes and anti-modes (Algorithm 1).

    The highest level ``(y(1-y))^i M^(i)`` is an exact polynomial of degree ``i-1``
    (Lemma 4). Its roots are bracketed by running the same cascade over its own
    polynomial derivatives, so no eigenvalue solver is needed, and the roots are
    then carried down one level at a time to ``M''`` using Lemma 2 edge signs.

    Where the scale polynomial is zero at an edge (or within rounding of it), the
    levels' signs are unresolved on a stretch next to that edge. The bracket of the
    edge interval then moves its edge end inward across the stretch (see
    :func:`_zero_splits`), so a root is never placed on the edge itself, and every
    level takes its edge sign from the same test of ``s(edge)`` as the tail
    verdict (see :func:`_level_edges` and :func:`_poly_edges`).

    Args:
        engine: Engine for the coefficient layout.
        a: Coefficients, shape (k,).

    Returns:
        ``(u, mask)`` - roots in logit coordinates (``y = sigmoid(u)``), sorted and
        padded with ``UMAX``, and a boolean mask of valid entries. The static capacity
        is ``2 * engine.istar - 3``, exactly Proposition 1's bound on the roots of
        ``M''`` (``2 * floor((k - 1) / 2) - 1``), so no root can be dropped.

    References:
        Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
        Properties of the Metalog Distribution. Darden Business School Working
        Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
    """
    mu, s = engine.split(a)
    i = engine.istar
    rows_y, rows_z = engine._rational[i]
    # Lemma 4: degree <= i-1
    dot = partial(_dot_in_order, reproducible=True)
    cy, cz = dot(s, rows_y)[:i], dot(s, rows_z)[:i]
    u, m = jnp.zeros((0,)), jnp.zeros((0,), bool)
    for mm in range(i - 2, -1, -1):
        poly = _PolyLevel(cy, cz, mm)
        u, m = _cascade_step(poly, None, mu, s, u, m, _poly_edges(engine, poly, mu, s))
    for j in range(i - 1, 1, -1):
        u, m = _cascade_step(engine, j, mu, s, u, m, _level_edges(engine, j, mu, s))
    return u, m
