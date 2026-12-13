# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: Sklar's invariants.

Constitution Principle VI asks every copula family for the Sklar invariants
(Sklar 1959; Segers, Sibuya & Tsukahara 2017; Demarta & McNeil 2005), and
research.md R19 lists them. Those that hold whatever the marginals are here (the
joint samples' KS tests against their marginals are in
test_copula_marginal_properties.py):

- copula samples have uniform margins on data without ties (SC-003, R6);
- the copula is invariant under strictly increasing transforms of the columns,
  because both families depend on the data only through their ranks;
- fitting a model's own samples recovers its dependence within sampling error;
- outputs with a different row padding match (R22: "matches", not identical).

The Student-t family adds self-fit recovery: on multivariate t data with a known
correlation and degrees of freedom, ``fit_copula`` recovers rho as
sin(pi tau_b / 2) (R8) and nu by profile likelihood over its grid (R9).

copula_helpers.py describes the datasets, fits and shared settings.
"""

from unittest import mock

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, event, given
from scipy import stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
)
from metalog_jax.copula.enums import (
    CopulaFamily,
    DegreesOfFreedomMethod,
    _RankPadding,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.metalog import Metalog
from tests.property import strategies
from tests.property.copula_helpers import (
    _FIXED_METHODS,
    _FIXED_MIX_DATASETS,
    _KS_ALPHA,
    _NUM_DRAWS,
    _SAMPLE_SEED,
    FEW,
    _BoundedCompileCacheTestCase,
    _certified_entries,
    _fit,
    _fit_dataset,
    _interior_uniforms,
    _rv_params,
    _to_variable_scale,
)

# The refit's own sampling seed, apart from the model's
_REFIT_SAMPLE_SEED = 8

# Kendall's tau of the refit's samples against the model's own samples, in
# standard errors. Under independence tau-hat from m rows has variance
# 2 (2m + 5) / (9 m (m - 1)), about 4 / (9 m), and dependence only lowers it; the
# refit sees n rows and each tau-hat is taken from _NUM_DRAWS draws. A two-sided
# 4.5 standard errors is a false-failure rate of 7e-6 per pair, below 5e-3 over
# 6 pairs at the nightly profile's 100 examples. The empirical beta copula's own
# smoothing moves tau by O(1 / n), far inside one standard error.
_TAU_STANDARD_ERRORS = 4.5

# A minimum row count above every size in COPULA_SAMPLE_SIZES rounded up to a
# power of two (256 and 512), so patching it changes every dataset's n_pad
_LARGER_MIN_ROWS = 1024

# Padded against unpadded evaluation is held to the tolerances table (R22):
# absolute 1e-10 on the empirical beta CDFs and 1e-8 on the log density
# (contracts/python-api.md § Tolerances). A new padding changes the shapes that
# sums reduce over and the size of the rank-lattice window, so only rounding
# and the window's truncation (below 1e-30 per term, R21) may differ. The
# Student-t copula_cdf never sees the padding, so it's held bit-for-bit instead.
_CDF_ATOL = 1e-10
_LOGPDF_ATOL = 1e-8

# Student-t self-fit recovery (research.md R8, R9). The fitted rho is
# sin(pi tau_b / 2) of the data: tau-b is a ratio of integer pair counts, so
# the model and scipy.stats.kendalltau agree to rounding, and 1e-12 leaves room
# for the sine. The other two are sampling error at the STUDENT_T_SAMPLE_SIZE
# rows of strategies.student_t_copula_datasets(), measured by a NumPy replica
# of the R8 and R9 fit over 200 seeds of every STUDENT_T_DF, DEPENDENCE and
# COPULA_DIMS case. On the tau scale each entry's error had a standard
# deviation of at most 0.0106 (nu = 3, independence), so 0.055 is over 5
# standard deviations. log(nu-hat / nu) had one of at most 0.18 (nu = 10,
# d = 2), its widest seen 0.51, so nu-hat within a factor 2.5 of nu is over 5.
_ESTIMATOR_ATOL = 1e-12
_RECOVERED_TAU_ATOL = 0.055
_RECOVERED_LOG_DF_ATOL = np.log(2.5)

# Strictly increasing maps of the real line. Applied to a column they change its
# values but not its ranks, so they leave the empirical beta copula unchanged.
_INCREASING_TRANSFORMS = {
    "exp": np.exp,
    "cubic_plus_linear": lambda x: x**3 + x,
}


def _real_line_marginal():
    """A pre-fitted unbounded metalog, whose support holds any finite data.

    Returns:
        Metalog: The 3-term logistic metalog, a = (0, 1, 0), which is feasible.
    """
    params = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=3,
    )
    return Metalog(params, jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64))


def _dependence_parameters(model):
    """The fitted copula's own parameters, the ones its family fits from ranks.

    Args:
        model: A fitted copula.

    Returns:
        dict[str, np.ndarray]: The empirical beta copula's ranks of its real
            rows, or the Student-t copula's correlation, degrees of freedom and
            whether Higham's projection repaired the correlation.
    """
    if model.family == CopulaFamily.EMPIRICAL_BETA:
        return {"ranks": np.asarray(model.ranks)[: int(model.num_rows)]}
    return {
        name: np.asarray(getattr(model, name))
        for name in ("correlation", "df", "projected")
    }


def _assert_same_dependence(actual, expected, err_msg=""):
    """Both models have identical (bit-for-bit) dependence parameters.

    Args:
        actual: A fitted copula.
        expected: A fitted copula of the same family.
        err_msg: Context for a failure.
    """
    expected_parameters = _dependence_parameters(expected)
    for name, value in _dependence_parameters(actual).items():
        np.testing.assert_array_equal(
            value, expected_parameters[name], err_msg=f"{err_msg} {name}"
        )


def _kendall_taus(samples):
    """Kendall's tau of every pair of columns.

    Args:
        samples: An (m, d) sample.

    Returns:
        np.ndarray: The d (d - 1) / 2 pairwise taus, pairs in row-major order.
    """
    dim = samples.shape[1]
    return np.array(
        [
            stats.kendalltau(samples[:, i], samples[:, j]).statistic
            for i in range(dim)
            for j in range(i + 1, dim)
        ]
    )


def _tau_tolerance(num_rows):
    """The allowed gap between the refit's and the model's sample taus.

    Args:
        num_rows: The number of rows the refit sees.

    Returns:
        float: _TAU_STANDARD_ERRORS standard errors of the difference, from the
            independence variance of tau-hat, which bounds it under dependence.
    """

    def variance(m):
        return 2 * (2 * m + 5) / (9 * m * (m - 1))

    standard_error = np.sqrt(variance(num_rows) + 2 * variance(_NUM_DRAWS))
    return _TAU_STANDARD_ERRORS * standard_error


class SklarInvariantsTest(parameterized.TestCase):
    """Sklar's invariants that hold whatever the marginals (Principle VI).

    The copula sees the data only through their ranks, so these fit the fixed
    marginal mix (_FIXED_BOUNDEDNESS) and keep JAX's caches.
    """

    @FEW
    @given(dataset=_FIXED_MIX_DATASETS, family=strategies.copula_families())
    def test_copula_samples_have_uniform_margins(self, dataset, family):
        """Each copula_rvs column passes a KS test against U(0, 1) on tie-free data."""
        # copula_datasets() rejects ties, so each column's ranks are 1..n and every
        # empirical beta margin is exactly uniform (SC-003, R6); a Student-t
        # copula's margins are uniform by construction (R10)
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        samples = np.asarray(model.copula_rvs(_rv_params(_SAMPLE_SEED)))
        self.assertEqual(samples.shape, (_NUM_DRAWS, len(dataset.boundedness)))
        for j, column in enumerate(samples.T):
            pvalue = stats.kstest(column, "uniform").pvalue
            self.assertGreater(pvalue, _KS_ALPHA, msg=f"column {j}")

    @FEW
    @given(dataset=_FIXED_MIX_DATASETS, family=strategies.copula_families())
    def test_copula_is_invariant_under_increasing_transforms(self, dataset, family):
        """Increasing maps of the columns give identical parameters and copula_cdf.

        The empirical beta copula keeps the data's ranks; the Student-t copula's
        correlation comes from Kendall's tau-b and its degrees of freedom from
        the pseudo-observations R / (n + 1), both functions of the ranks alone.
        The Student-t copula_cdf is a fixed-seed lattice integration of those
        parameters at each point (R12): deterministic, so identical parameters
        give identical bits, whatever its integration error is.
        """
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        uniforms = jnp.asarray(_interior_uniforms(len(dataset.boundedness)))
        expected_cdf = np.asarray(model.copula_cdf(uniforms))
        # The transformed data can leave the columns' supports, so its marginal is
        # one pre-fitted unbounded metalog for every column; the copula depends on
        # the ranks alone, so a different marginal mustn't change it either
        marginal = _real_line_marginal()
        for name, transform in _INCREASING_TRANSFORMS.items():
            moved = transform(dataset.data)
            # Rounding could merge two values a strictly increasing map keeps apart
            assume(np.all(np.isfinite(moved)) and strategies.is_tie_free(moved))
            transformed = _fit(moved, dataset, marginal, family)
            _assert_same_dependence(transformed, model, err_msg=name)
            transformed_cdf = np.asarray(transformed.copula_cdf(uniforms))
            np.testing.assert_array_equal(transformed_cdf, expected_cdf, err_msg=name)

    @FEW
    @given(dataset=_FIXED_MIX_DATASETS, family=strategies.copula_families())
    def test_refitting_own_samples_recovers_kendall_tau(self, dataset, family):
        """A refit on n of the model's samples keeps its pairwise Kendall's tau.

        A Student-t refit's population tau, (2 / pi) arcsin rho, is the tau-b of
        the rows it saw (R8), unless Higham's projection moved rho, so it's held
        to the same sampling error.
        """
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        draws = np.asarray(model.rvs(_rv_params(_SAMPLE_SEED)))
        num_rows = dataset.data.shape[0]
        # n rows keep the refit in the model's padding band, so nothing compiles anew
        refit_data = draws[:num_rows]
        entries = _certified_entries(refit_data, dataset, _FIXED_METHODS)
        refit = _fit(refit_data, dataset, entries, family)
        refit_draws = np.asarray(refit.copula_rvs(_rv_params(_REFIT_SAMPLE_SEED)))
        np.testing.assert_allclose(
            _kendall_taus(refit_draws),
            _kendall_taus(draws),
            rtol=0,
            atol=_tau_tolerance(num_rows),
        )


class PaddingInvariantsTest(parameterized.TestCase):
    """Outputs don't depend on how far the ranks are padded (R22)."""

    @FEW
    @given(dataset=_FIXED_MIX_DATASETS, family=strategies.copula_families())
    def test_padded_outputs_match_unpadded_ones(self, dataset, family):
        """A larger n_pad gives the same parameters and matching copula_cdf and logpdf.

        The Student-t fit ranks over padded rows too, with the padding mask
        excluding them from its pseudo-observations (R9). Its tau-b comes from
        sorts and integer counts and its nu from an argmax, so its parameters
        are held identical, as the ranks are.
        """
        entries = _certified_entries(dataset.data, dataset, _FIXED_METHODS)
        model = _fit(dataset.data, dataset, entries, family)
        uniforms = _interior_uniforms(len(dataset.boundedness))
        points = jnp.asarray(_to_variable_scale(model, uniforms))
        uniforms = jnp.asarray(uniforms)
        expected_cdf = np.asarray(model.copula_cdf(uniforms))
        expected_logpdf = np.asarray(model.logpdf(points))
        # n_pad is the next power of two at or above max(n, MIN_ROWS), fixed at fit
        # time as a static field, so raising MIN_ROWS pads the same ranks further
        with mock.patch.object(_RankPadding.MIN_ROWS, "_value_", _LARGER_MIN_ROWS):
            padded = _fit(dataset.data, dataset, entries, family)
            padded_cdf = np.asarray(padded.copula_cdf(uniforms))
            padded_logpdf = np.asarray(padded.logpdf(points))
        if family == CopulaFamily.EMPIRICAL_BETA:
            # Only the empirical beta model keeps its padded ranks
            self.assertEqual(padded.num_padded_rows, _LARGER_MIN_ROWS)
            self.assertLess(model.num_padded_rows, padded.num_padded_rows)
            self.assertEqual(int(padded.num_rows), int(model.num_rows))
        _assert_same_dependence(padded, model, err_msg="padded")
        if family == CopulaFamily.STUDENT_T:
            # The Student-t model keeps no padded ranks: its copula_cdf is a
            # fixed-seed lattice integration of the identical correlation and
            # nu at the same points, in tiles of one fixed size (R12, R22), so
            # padding can't reach it. Its 1e-4 integration error is against the
            # true value, and is the same error on both sides.
            np.testing.assert_array_equal(padded_cdf, expected_cdf)
        else:
            np.testing.assert_allclose(padded_cdf, expected_cdf, rtol=0, atol=_CDF_ATOL)
        np.testing.assert_allclose(
            padded_logpdf, expected_logpdf, rtol=0, atol=_LOGPDF_ATOL
        )


class StudentTRecoveryTest(_BoundedCompileCacheTestCase):
    """A Student-t fit of multivariate t data recovers its rho and nu (R8, R9)."""

    @FEW
    @given(dataset=strategies.student_t_copula_datasets())
    def test_self_fit_recovers_correlation_and_df(self, dataset):
        """The fitted rho is sin(pi tau_b / 2) of the data, near the truth, as is nu.

        The copula depends on the data only through their ranks, so one
        pre-fitted real-line marginal serves every column and no marginal is
        fitted. Kendall's tau-b of the data, mapped by sin(pi tau / 2), is the
        estimator itself (R8), held to rounding unless Higham's projection
        repaired it; against the true rho it's held to sampling error on the
        tau scale. nu, chosen by profile likelihood over the grid, is held to
        sampling error on the log scale.
        """
        dim = dataset.correlation.shape[0]
        model = fit_copula(
            jnp.asarray(dataset.data),
            _real_line_marginal(),
            list(range(dim)),
            family=CopulaFamily.STUDENT_T,
        )
        self.assertEqual(model.df_method, DegreesOfFreedomMethod.PROFILE_LIKELIHOOD)
        rows, columns = np.triu_indices(dim, k=1)
        correlation = np.asarray(model.correlation)[rows, columns]
        if bool(model.projected):
            event("Higham's projection repaired the correlation")
        else:
            np.testing.assert_allclose(
                correlation,
                np.sin(np.pi / 2 * _kendall_taus(dataset.data)),
                rtol=0,
                atol=_ESTIMATOR_ATOL,
            )
        # tau = (2 / pi) arcsin rho holds for every elliptical copula, the t
        # included (Lindskog, McNeil & Schmock 2003)
        np.testing.assert_allclose(
            strategies.gaussian_kendall_tau(correlation),
            strategies.gaussian_kendall_tau(dataset.correlation[rows, columns]),
            rtol=0,
            atol=_RECOVERED_TAU_ATOL,
        )
        self.assertLessEqual(
            abs(np.log(float(model.df) / dataset.df)), _RECOVERED_LOG_DF_ATOL
        )


if __name__ == "__main__":
    absltest.main()
