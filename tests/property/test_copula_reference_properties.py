# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: agreement with SciPy references.

Both copulas are compared, on generated data with and without ties, with
references written with SciPy apart from the library (constitution III):

- P-R1: the empirical beta ``copula_logpdf`` and ``copula_cdf`` are the mean
  over the rows of products of beta densities and cdfs at the data's average
  ranks (Segers, Sibuya & Tsukahara 2017, eqs. (2.2) and (2.4)), as
  ``tests/unit/copula/reference.py`` writes them, with the ranks from
  ``scipy.stats.rankdata``;
- P-R2: the Student-t ``copula_logpdf`` and ``copula_cdf`` are
  ``scipy.stats.multivariate_t`` at the t quantiles of the uniforms (Demarta &
  McNeil 2005), and the fitted correlation is sin(pi tau_b / 2) of
  ``scipy.stats.kendalltau`` before any repair.

Coverage (FR-047a): each property draws its family, both term orders, the three
dependence cases, dimensions 2 and 4 and marginals of all four boundedness types
from ``strategies.copula_mix_datasets()``, with tied data from
``strategies.tied_copula_datasets()`` in about half the examples. Each marginal
is fitted by Feasible (copula_helpers.py describes the fits and shared
settings).
"""

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import event, given
from hypothesis import strategies as st
from scipy import stats

from metalog_jax.copula.enums import CopulaFamily
from tests.property import strategies
from tests.property.copula_helpers import (
    _FIXED_METHODS,
    _FIXED_NUM_ROWS,
    FEW,
    _fit_dataset,
    _interior_uniforms,
)
from tests.unit.copula import reference

# The contract's tolerances against the references (research R12): 1e-8 on a
# copula log density (1.5e-13 measured), 1e-10 on the empirical beta copula cdf
# (1.4e-14 measured), and 1e-12 on the correlation, which only the sine's
# rounding separates from sin(pi tau_b / 2) when both count the same pairs.
_LOGPDF_ATOL = 1e-8
_EMPIRICAL_BETA_CDF_ATOL = 1e-10
_CORRELATION_ATOL = 1e-12

# The Student-t copula cdf is a numerical integral whose contract is an
# absolute 1e-4 for 2 <= d <= 20 (research R12; 8e-5 measured against SciPy,
# close to the contract). The comparison uses that contract tolerance and no
# other: a failure here means the integral misses its contract, not that the
# test is too strict. SciPy's own randomized integral, at the points and seed
# below, varied by about 3e-6 between seeds, far inside it.
_STUDENT_T_CDF_ATOL = 1e-4
_SCIPY_CDF_MAXPTS = 100_000
_SCIPY_CDF_SEED = 0

# Tie-free data at one row count, or tied data at both, each in about half of
# the examples
_DATASETS = st.one_of(
    strategies.copula_mix_datasets(num_rows=_FIXED_NUM_ROWS),
    strategies.copula_mix_datasets(tied=True),
)


def _fit(dataset, family):
    """Fit the dataset with a Feasible marginal per column.

    Args:
        dataset: A CopulaDataset.
        family: The CopulaFamily.

    Returns:
        MetalogCopula: The fitted model.
    """
    return _fit_dataset(dataset, _FIXED_METHODS, family)


def _note_ties(dataset):
    """Record whether the example's data hold ties.

    Args:
        dataset: A CopulaDataset.
    """
    event("no ties" if strategies.is_tie_free(dataset.data) else "tied data")


def _student_t_logpdf(u, correlation, df):
    """The Student-t copula log density at uniforms, from SciPy.

    log c(u) = log t_{nu,P}(q) - sum_j log t_nu(q_j), with q_j = t_nu^-1(u_j).

    Args:
        u: (m, d) uniforms.
        correlation: The (d, d) correlation P.
        df: The degrees of freedom nu.

    Returns:
        np.ndarray: The (m,) copula log densities.
    """
    q = stats.t.ppf(u, df)
    joint = stats.multivariate_t(np.zeros(u.shape[1]), correlation, df=df)
    return joint.logpdf(q) - np.sum(stats.t.logpdf(q, df), axis=1)


def _student_t_cdf(u, correlation, df):
    """The Student-t copula cdf at uniforms, from SciPy's integral.

    C(u) = t_{nu,P}(t_nu^-1(u_1), ..., t_nu^-1(u_d)).

    Args:
        u: (m, d) uniforms.
        correlation: The (d, d) correlation P.
        df: The degrees of freedom nu.

    Returns:
        np.ndarray: The (m,) copula cdfs.
    """
    joint = stats.multivariate_t(np.zeros(u.shape[1]), correlation, df=df)
    return np.array(
        [
            joint.cdf(q, maxpts=_SCIPY_CDF_MAXPTS, random_state=_SCIPY_CDF_SEED)
            for q in stats.t.ppf(u, df)
        ]
    )


class EmpiricalBetaReferenceTest(parameterized.TestCase):
    """P-R1: the empirical beta copula against the beta mixture."""

    @FEW
    @given(dataset=_DATASETS)
    def test_empirical_beta_matches_the_beta_mixture(self, dataset):
        """P-R1: copula_logpdf and copula_cdf at the data's average ranks."""
        _note_ties(dataset)
        model = _fit(dataset, CopulaFamily.EMPIRICAL_BETA)
        ranks = stats.rankdata(dataset.data, method="average", axis=0)
        u = _interior_uniforms(model.dim)
        np.testing.assert_allclose(
            np.asarray(model.copula_logpdf(jnp.asarray(u))),
            reference.empirical_beta_logpdf(ranks, u),
            rtol=0,
            atol=_LOGPDF_ATOL,
        )
        np.testing.assert_allclose(
            np.asarray(model.copula_cdf(jnp.asarray(u))),
            reference.empirical_beta_cdf(ranks, u),
            rtol=0,
            atol=_EMPIRICAL_BETA_CDF_ATOL,
        )


class StudentTReferenceTest(parameterized.TestCase):
    """P-R2: the Student-t copula against SciPy's multivariate t."""

    @FEW
    @given(dataset=_DATASETS)
    def test_student_t_matches_scipy_multivariate_t(self, dataset):
        """P-R2: correlation sin(pi tau_b / 2); copula_logpdf and copula_cdf.

        The density and the cdf are compared at the fitted correlation and
        degrees of freedom. The correlation is compared with Kendall's tau-b
        of the data only when Higham's projection did not repair it.
        """
        _note_ties(dataset)
        model = _fit(dataset, CopulaFamily.STUDENT_T)
        correlation = np.asarray(model.correlation)
        df = float(model.df)
        if bool(model.projected):
            event("Higham's projection repaired the correlation")
        else:
            rows, columns = np.triu_indices(model.dim, k=1)
            tau_b = [
                stats.kendalltau(dataset.data[:, i], dataset.data[:, j]).statistic
                for i, j in zip(rows, columns, strict=True)
            ]
            np.testing.assert_allclose(
                correlation[rows, columns],
                np.sin(np.pi / 2 * np.asarray(tau_b)),
                rtol=0,
                atol=_CORRELATION_ATOL,
            )
        u = _interior_uniforms(model.dim)
        np.testing.assert_allclose(
            np.asarray(model.copula_logpdf(jnp.asarray(u))),
            _student_t_logpdf(u, correlation, df),
            rtol=0,
            atol=_LOGPDF_ATOL,
        )
        np.testing.assert_allclose(
            np.asarray(model.copula_cdf(jnp.asarray(u))),
            _student_t_cdf(u, correlation, df),
            rtol=0,
            atol=_STUDENT_T_CDF_ATOL,
        )


if __name__ == "__main__":
    absltest.main()
