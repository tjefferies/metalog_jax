"""The independent monotonicity check: the tests' reference for a valid distribution.

The check is defined in the spec of the property contracts (spec.md, section
"Terms used in the requirements", "Independent monotonicity check"). It evaluates
a metalog's quantile function M, before any transform for bounds, at
``LOGIT_COUNT`` probabilities whose logits are evenly spaced from ``LOGIT_LOWER``
to ``LOGIT_UPPER``, so it runs from tail to tail. A step is the difference between
two consecutive values. A step below ``-STEP_TOLERANCE`` times the coefficients'
size (the largest absolute coefficient) is a decrease, one above
``+STEP_TOLERANCE`` times that size is a rise, and any other step is undecided.
The check decides infeasible when at least one step is a decrease, feasible when
every step is a rise, and otherwise cannot decide; callers skip a case it cannot
decide.

The constitution's principle III asks for references written apart from the
code they check, so nothing here calls the library's feasibility certificate or
its evaluation code. M is built in NumPy float64 from the papers' definition,
M(y) = sum_j a_j (y - 1/2)^p_j logit(y)^l_j (Keelin 2016, Definition 1;
Baucells et al. 2025, Section 2), with each term's power and logit flag from
``strategies.term_power``. The logit grid itself is the logit, so no logit is
recomputed from a rounded probability, and y - 1/2 is computed as tanh(u / 2) / 2,
which loses nothing to cancellation near y = 1/2.

Example:
    >>> monotonicity_verdict([0.0, 1.0])  # the logistic distribution
    <Verdict.FEASIBLE: 2>
"""
# Copyright: Travis Jefferies 2026

import enum
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from metalog_jax.feasibility import TermOrder
from tests.property.strategies import term_power

# Number of probabilities the check evaluates M at (spec.md, Terms, "Independent
# monotonicity check")
LOGIT_COUNT: Final = 2001
# Smallest and largest logit of those probabilities: about 2e-9 and 1 - 2e-9
# (spec.md, Terms, "Independent monotonicity check")
LOGIT_LOWER: Final = -20.0
LOGIT_UPPER: Final = 20.0
# A step decides when its magnitude passes this multiple of the coefficients'
# size (spec.md, Terms, "Independent monotonicity check"; research.md, R12)
STEP_TOLERANCE: Final = 1e-13


@enum.unique
class Verdict(enum.Enum):
    """What the independent monotonicity check decides for one coefficient vector.

    Attributes:
        INFEASIBLE: At least one step is a decrease, so M decreases somewhere.
        FEASIBLE: Every step is a rise, so M increases on the whole grid.
        UNDECIDED: No step is a decrease and at least one step is undecided. A
            property skips such a case and does not count it.
    """

    INFEASIBLE = enum.auto()
    FEASIBLE = enum.auto()
    UNDECIDED = enum.auto()


def check_logits() -> NDArray[np.float64]:
    """Return the logits the check evaluates M at, evenly spaced and increasing.

    Returns:
        ``LOGIT_COUNT`` logits from ``LOGIT_LOWER`` to ``LOGIT_UPPER``.
    """
    return np.linspace(LOGIT_LOWER, LOGIT_UPPER, LOGIT_COUNT, dtype=np.float64)


def quantiles(
    a: ArrayLike, *, order: TermOrder = TermOrder.METALOG_2
) -> NDArray[np.float64]:
    """Evaluate the unbounded metalog M at the check's probabilities.

    Args:
        a: Coefficients, shape (num_terms,) or a batch of shape (..., num_terms).
        order: The term order the coefficients are in.

    Returns:
        M at each probability of ``check_logits()``, shape (..., LOGIT_COUNT).
    """
    a = np.asarray(a, dtype=np.float64)
    logits = check_logits()
    centred = 0.5 * np.tanh(0.5 * logits)  # sigmoid(u) - 1/2, without cancellation
    columns = []
    for j in range(1, a.shape[-1] + 1):
        power, with_logit = term_power(j, order)
        columns.append(centred**power * (logits if with_logit else 1.0))
    return a @ np.stack(columns)


def monotonicity_verdicts(
    a: ArrayLike, *, order: TermOrder = TermOrder.METALOG_2
) -> tuple[Verdict, ...]:
    """Decide each coefficient vector of a batch, all in one vectorised pass.

    A vector with a not-a-number value has no step that decides, so it is
    undecided.

    Args:
        a: A batch of coefficient vectors, shape (batch, num_terms).
        order: The term order the coefficients are in.

    Returns:
        One verdict per vector, in the batch's order.

    Raises:
        ValueError: If ``a`` isn't two-dimensional.
    """
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2:  # a batch is (batch, num_terms)
        raise ValueError(f"expected a batch of shape (batch, num_terms), got {a.shape}")
    steps = np.diff(quantiles(a, order=order), axis=-1)
    tolerance = STEP_TOLERANCE * np.max(np.abs(a), axis=-1, keepdims=True)
    decreases = np.any(steps < -tolerance, axis=-1)
    rises = np.all(steps > tolerance, axis=-1)
    return tuple(
        _verdict(decrease=decrease, rise=rise)
        for decrease, rise in zip(decreases, rises, strict=True)
    )


def _verdict(*, decrease: bool, rise: bool) -> Verdict:
    """Combine whether any step is a decrease and whether every step is a rise."""
    if decrease:
        return Verdict.INFEASIBLE
    return Verdict.FEASIBLE if rise else Verdict.UNDECIDED


def monotonicity_verdict(
    a: ArrayLike, *, order: TermOrder = TermOrder.METALOG_2
) -> Verdict:
    """Decide one coefficient vector.

    Args:
        a: Coefficients, shape (num_terms,).
        order: The term order the coefficients are in.

    Returns:
        The check's verdict for the vector.

    Raises:
        ValueError: If ``a`` isn't one-dimensional.
    """
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"expected one vector of shape (num_terms,), got {a.shape}")
    return monotonicity_verdicts(a[np.newaxis], order=order)[0]
