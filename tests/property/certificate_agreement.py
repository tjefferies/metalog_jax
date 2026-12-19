"""The feasibility certificate against the independent monotonicity check.

Property P-F1 (contracts/property-catalogue.md, section F, of the
property-contracts spec) compares the certificate (``check_feasibility``) with the
independent monotonicity check (monotonicity.py) on coefficient vectors whose
scale polynomial is zero at an edge. Two tests state it:
test_feasibility_properties.py at 4 to 9 and 16 terms, and
tests/validation/test_certificate_high_terms.py at 20 and 30 terms. Both read the
spec's requirements through this module, so they agree on what a disagreement
is:

- FR-001: where the check decides infeasible, the certificate must not report
  feasible. A certificate that does is a false certificate.
- FR-001a (b): where the check decides feasible, the certificate must report
  feasible, unless its report places the decrease outside the check's range: a
  failing tail verdict, or a root of M'' with a negative slope at a probability
  whose logit is beyond the check's range of -20 to 20. A root out there with a
  slope that isn't negative places no decrease there. Any other rejection is a
  false rejection.

Vectors the check cannot decide are skipped.
"""
# Copyright: Travis Jefferies 2026

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logit

from metalog_jax.feasibility import (
    Engine,
    FeasibilityReport,
    check_feasibility,
    get_engine,
)
from tests.property.monotonicity import (
    LOGIT_LOWER,
    LOGIT_UPPER,
    Verdict,
    monotonicity_verdicts,
)
from tests.property.strategies import EdgeZeroBatch


@functools.partial(jax.jit, static_argnames=("engine",))
def _batch_reports(engine: Engine, batch: jax.Array) -> FeasibilityReport:
    """Return check_feasibility's report for each row of batch, compiled per shape."""
    return jax.vmap(lambda a: check_feasibility(engine, a))(batch)


def decrease_beyond_the_check(report: FeasibilityReport) -> bool:
    """Return whether the report places a decrease outside the check's logit range.

    This is the exception of FR-001a (b): a failing tail verdict, or a root of
    M'' with a negative slope at a probability whose logit is beyond the
    check's range of -20 to 20. A root beyond that range whose slope isn't
    negative doesn't count, because M doesn't decrease there.

    Args:
        report: One vector's FeasibilityReport, with NumPy leaves.

    Returns:
        True if the report places the decrease beyond the check's range.
    """
    if not (report.tail_feasible_zero and report.tail_feasible_one):
        return True
    root_logits = logit(report.roots)  # NaN padding stays NaN and compares False
    beyond = (root_logits < LOGIT_LOWER) | (root_logits > LOGIT_UPPER)
    return bool(np.any(beyond & (report.slopes < 0)))


def _disagreement(verdict: Verdict, report: FeasibilityReport) -> str | None:
    """Return how the certificate's report contradicts the check's verdict, or None.

    Args:
        verdict: The monotonicity check's Verdict for one vector.
        report: The certificate's FeasibilityReport for it, with NumPy leaves.

    Returns:
        A description of the contradiction, or None if there is none. An
        undecided verdict never contradicts the certificate.
    """
    if verdict is Verdict.INFEASIBLE and report.feasible:
        return "false certificate: the certificate reports feasible"
    if (
        verdict is Verdict.FEASIBLE
        and not report.feasible
        and not decrease_beyond_the_check(report)
    ):
        return "false rejection: the certificate reports infeasible"
    return None


def _describe(
    batch: EdgeZeroBatch, row: int, verdict: Verdict, report: FeasibilityReport
) -> str:
    """Return the failure text for one vector: enough to pin it with ``@example``.

    Args:
        batch: The batch the vector comes from.
        row: The vector's row in the batch.
        verdict: The check's verdict for the vector.
        report: The certificate's report for the vector, with NumPy leaves.

    Returns:
        The settings, the coefficients at full precision, the verdict and
        every field of the report.
    """
    fields = "\n".join(
        f"  {field.name}={np.asarray(getattr(report, field.name)).tolist()}"
        for field in dataclasses.fields(report)
    )
    return (
        f"row {row}: num_terms={batch.num_terms}, term_order={batch.term_order!r}, "
        f"edge={batch.edge}, exact={batch.exact}\n"
        f"  coefficients={batch.coefficients[row].tolist()}\n"
        f"  check: {verdict}\n{fields}"
    )


def certificate_disagreements(batch: EdgeZeroBatch) -> list[str]:
    """Return every vector of a batch on which the certificate and check disagree.

    The certificate disagrees with the independent monotonicity check when it
    certifies a vector the check decides infeasible (FR-001), or rejects a
    vector the check decides feasible without placing the decrease beyond the
    check's range (FR-001a (b); see ``decrease_beyond_the_check``). Vectors the
    check cannot decide are skipped.

    Args:
        batch: An EdgeZeroBatch, such as one ``strategies.edge_zero_coefficients``
            draws.

    Returns:
        One description per disagreeing vector, with the kind of disagreement,
        its coefficients at full precision, k, term order, edge, exactness, the
        check's verdict and the full report.
    """
    engine = get_engine(batch.num_terms, batch.term_order)
    reports = jax.tree.map(
        np.asarray, _batch_reports(engine, jnp.asarray(batch.coefficients))
    )
    verdicts = monotonicity_verdicts(batch.coefficients, order=batch.term_order)
    found = []
    for row, verdict in enumerate(verdicts):
        report = jax.tree.map(lambda leaf, row=row: leaf[row], reports)
        disagreement = _disagreement(verdict, report)
        if disagreement is not None:
            found.append(f"{disagreement}\n{_describe(batch, row, verdict, report)}")
    return found


def agreement_failure(batch: EdgeZeroBatch) -> str | None:
    """Return the failure message for a batch the certificate gets wrong, or None.

    Args:
        batch: An EdgeZeroBatch, such as one ``strategies.edge_zero_coefficients``
            draws.

    Returns:
        None if the certificate agrees with the check on every vector, else
        how many vectors disagree and every one of ``certificate_disagreements``.
    """
    found = certificate_disagreements(batch)
    if not found:
        return None
    return f"{len(found)} of {len(batch.coefficients)} vectors disagree:\n\n" + (
        "\n\n".join(found)
    )
