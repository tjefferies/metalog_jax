# Copyright: Travis Jefferies 2026
"""Property-based tests of the joint model's identities.

The property names follow contracts/property-catalogue.md, section C, of the
property-contracts spec:

- P-C15: every marginal of a fitted joint model passes the feasibility
  certificate and isn't one the independent monotonicity check
  (monotonicity.py) decides infeasible, whatever its entry kind: fit settings,
  three-quantile settings or a metalog already fitted (constitution II, III).
  A model that fits keeps Sklar's sample identity on its own draws, and its log
  density is finite at each of them. A rejected marginal makes the fit raise
  the infeasibility error naming the first failing column, and a batch raises
  that dataset's error.

copula_helpers.py describes the shared settings. The entries come from
``strategies.copula_marginal_entries()``, whose columns draw their static
fields, so the class clears JAX's caches every few examples. A failure shrinks
to a minimal counterexample; pin it with ``@example`` and, if it's a real bug,
add a regression test in tests/unit/copula.
"""

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from hypothesis import event, example, given
from jax.experimental import checkify

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.copula.enums import CopulaFamily
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import fit_spt_metalog
from metalog_jax.utils import DEFAULT_Y
from tests.property import strategies
from tests.property.copula_helpers import (
    _SAMPLE_SEED,
    FEW,
    _BoundedCompileCacheTestCase,
    _rv_params,
)
from tests.property.monotonicity import Verdict, monotonicity_verdict

# The marginal cdf of a joint draw equals the copula draw it came from to
# 1e-10: the quantile and the cdf invert each other to rounding (spec FR-020;
# research.md, R12)
SKLAR_SAMPLE_ATOL = 1e-10
# Datasets in the batch that holds a rejected marginal
_BATCH_SIZE = 2

# A defect D2 counterexample: column 0 holds the Student-t sample of property
# P-F5's shrunk case, whose 12-term least-squares fit in the Keelin (2016) order
# passes the grid check and fails the certificate; column 1 is a lognormal
# sample with a three-quantile entry. Before every marginal was certified,
# fit_copula returned a model with that marginal.
_PINNED_HEAVY_TAILED = (0, "student_t", 0, 0.0)
_PINNED_ROWS = min(strategies.COPULA_SAMPLE_SIZES)
_PINNED_SEED = 20261219
PINNED_REJECTED_ENTRIES = strategies.CopulaMarginalEntries(
    dataset=strategies.CopulaDataset(
        data=np.column_stack(
            [
                strategies.heavy_tailed_values(*_PINNED_HEAVY_TAILED[1:]),
                np.exp(np.random.default_rng(_PINNED_SEED).normal(size=_PINNED_ROWS)),
            ]
        ),
        boundedness=(
            MetalogBoundedness.UNBOUNDED,
            MetalogBoundedness.STRICTLY_LOWER_BOUND,
        ),
        lower_bounds=(0.0, 0.0),
        upper_bounds=(0.0, 0.0),
        term_order=TermOrder.KEELIN_2016,
        variable_ids=(0, 1),
        correlation=np.eye(2),
    ),
    entries=(
        MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.OLS,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=12,
            term_order=TermOrder.KEELIN_2016,
        ),
        SPTMetalogParameters(
            boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
            alpha=0.1,
            lower_bound=0.0,
            upper_bound=0.0,
        ),
    ),
    kinds=(strategies.HEAVY_TAILED_ENTRY_KIND, "three_quantile"),
    heavy_tailed=_PINNED_HEAVY_TAILED,
)


def _column_verdict(values, entry):
    """Say whether a column's marginal is accepted, rejected or never made.

    The marginal is made as ``fit_copula`` makes it, apart from the
    certificate: fit settings are fitted to the column's values at DEFAULT_Y,
    three-quantile settings by ``fit_spt_metalog``, and a fitted metalog is
    taken as it is. The certificate then decides.

    Args:
        values: The column's n values.
        entry: The column's marginal entry.

    Returns:
        str: "accepted" or "rejected" by the certificate, or "other" when the
            marginal's own fit raises for another reason (a rank-deficient
            basis, an unsolved Lasso, a triplet its closed form refuses).
    """
    if isinstance(entry, MetalogParameters):
        data = MetalogInputData.from_values(jnp.asarray(values), DEFAULT_Y, False)
        outcome = strategies.fit_outcome(data, entry)
        if outcome.kind == "other":
            return "other"
        a, order = outcome.a, entry.term_order
    elif isinstance(entry, SPTMetalogParameters):
        try:
            marginal = fit_spt_metalog(jnp.asarray(values), entry)
        except (AssertionError, ValueError, checkify.JaxRuntimeError):
            return "other"
        a, order = marginal.a, marginal.term_order
    else:
        a, order = entry.a, entry.term_order
    return "accepted" if strategies.is_certified(a, order) else "rejected"


class CertifiedMarginalsPropertiesTest(_BoundedCompileCacheTestCase):
    """P-C15: every marginal of a fitted joint model is certified."""

    def assert_refused_at(self, fit_call, data, column):
        """The fit and a batch of it raise the infeasibility error at column."""
        pattern = rf"(?s)^column {column}: .*{strategies.INFEASIBILITY_MESSAGE}"
        with self.assertRaisesRegex(checkify.JaxRuntimeError, pattern) as alone:
            fit_call(data)
        # Spec FR-003a: a batch raises the error the failing dataset raises alone
        with self.assertRaises(checkify.JaxRuntimeError) as batch:
            fit_call(np.stack([data] * _BATCH_SIZE))
        self.assertEqual(str(batch.exception), str(alone.exception))

    def assert_model_is_valid(self, model):
        """Every marginal is certified, and the model's own draws are sound."""
        for j, marginal in enumerate(model.marginals):
            a = np.asarray(marginal.a)
            where = f"column {j}: a={a.tolist()}, term_order={marginal.term_order!r}"
            self.assertTrue(
                strategies.is_certified(a, marginal.term_order),
                f"a marginal fails the certificate: {where}",
            )
            self.assertIsNot(
                monotonicity_verdict(a, order=marginal.term_order),
                Verdict.INFEASIBLE,
                f"a marginal decreases on the check's grid: {where}",
            )
        draws = model.rvs(_rv_params(_SAMPLE_SEED))
        uniforms = np.asarray(model.copula_rvs(_rv_params(_SAMPLE_SEED)))
        for j, marginal in enumerate(model.marginals):
            np.testing.assert_allclose(
                np.asarray(marginal.cdf(draws[:, j])),
                uniforms[:, j],
                rtol=0,
                atol=SKLAR_SAMPLE_ATOL,
                err_msg=f"column {j}",
            )
        self.assertTrue(
            np.all(np.isfinite(np.asarray(model.logpdf(draws)))),
            "the log density of the model's own draws isn't finite",
        )

    @FEW
    @given(
        draw=strategies.copula_marginal_entries(),
        family=strategies.copula_families(),
    )
    @example(draw=PINNED_REJECTED_ENTRIES, family=CopulaFamily.EMPIRICAL_BETA)
    def test_every_marginal_is_certified_or_the_fit_names_its_column(
        self, draw, family
    ):
        """Marginals are certified, or the first rejected column is named."""
        data = draw.dataset.data
        verdicts = [
            _column_verdict(data[:, j], entry) for j, entry in enumerate(draw.entries)
        ]
        event(f"entries: {sorted(set(draw.kinds))}")
        if "other" in verdicts:
            event("a marginal's own fit raised another error")
            return

        def fit_call(x):
            return fit_copula(
                jnp.asarray(x),
                list(draw.entries),
                list(draw.dataset.variable_ids),
                family=family,
            )

        if "rejected" in verdicts:
            event("refused")
            self.assert_refused_at(fit_call, data, verdicts.index("rejected"))
            return
        event("fitted")
        self.assert_model_is_valid(fit_call(data))


if __name__ == "__main__":
    absltest.main()
