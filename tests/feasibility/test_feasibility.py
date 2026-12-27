# Copyright: Travis Jefferies 2026
"""Tests for metalog_jax.feasibility (a*, Algorithm 1, exact moments and modes).

References:
    Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
    Properties of the Metalog Distribution. Darden Business School Working
    Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
"""

import dataclasses
import itertools
import subprocess
import sys
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest, parameterized
from scipy.integrate import quad
from scipy.stats import lognorm

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
)
from metalog_jax.feasibility import (
    TermOrder,
    best_feasible_fit,
    check_feasibility,
    design_matrix,
    feasibility_function,
    fit_feasible,
    get_engine,
    highest_mode,
    project_onto_polyhedron,
    raw_moment,
    summary_stats,
)
from metalog_jax.feasibility.a_star import (
    NOT_CERTIFIED_MESSAGE,
    BatchFitResult,
    _certify_rows,
    _chunks,
    _Rounds,
    _run_round,
    solve_batch,
)
from metalog_jax.metalog import THETA_3, Metalog, fit
from metalog_jax.utils import DEFAULT_Y, DEFAULT_Y_FULL
from tests.integration.checked_calls import (
    assert_equivalent,
    assert_same_report,
    checked,
    checked_inside_jit,
    checked_per_member,
    comparison_data,
    member,
    message_of,
)

M2 = TermOrder.METALOG_2
SYMMETRIC_7_Y = jnp.array([0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
SYMMETRIC_7_X = jnp.array([2.0, 5.0, 8.0, 10.0, 13.0, 18.0, 30.0])
FIG1_A = jnp.array(
    [23.5, 35.02, -17.01, -81.6, 117.5, -77.2]
)  # paper, Figure 1 (6-metalog)
README_X, README_Y = jnp.array([1.0, 2, 4, 8, 12]), jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])
PAPER_X, PAPER_Y = (
    jnp.array([8.0, 12, 19, 20, 35, 40, 45]),
    (jnp.arange(1, 8) - 0.5) / 7,
)


def dense_min_g(engine, a, n=400_001):
    """Brute-force min of G = y(1-y)M' on a dense logit grid plus both corners."""
    u = jnp.concatenate([jnp.array([-1000.0, 1000.0]), jnp.linspace(-40.0, 40.0, n)])
    return float(jnp.min(jax.vmap(lambda uu: feasibility_function(engine, a, uu))(u)))


def quantile(engine, a, y):
    """Evaluate M(y) = mu(y - 1/2) + s(y - 1/2) * logit(y) with NumPy."""
    mu, s = engine.split(a)
    x = y - 0.5
    return np.polyval(np.asarray(mu)[::-1], x) + np.polyval(
        np.asarray(s)[::-1], x
    ) * np.log(y / (1 - y))


class TestAlgorithm1:
    """Air-tight inflection points (Algorithm 1) and the feasibility report."""

    def test_figure1_modes_and_antimode(self):
        """Figure 1 6-metalog: two modes around one anti-mode."""
        rep = check_feasibility(get_engine(6, M2), FIG1_A)
        roots = np.asarray(rep.roots)[~np.isnan(np.asarray(rep.roots))]
        np.testing.assert_allclose(
            roots, [0.19016242, 0.61548439, 0.93005277], atol=1e-7
        )
        np.testing.assert_array_equal(np.asarray(rep.is_mode)[:3], [True, False, True])
        assert bool(rep.feasible)

    def test_polynomial_only_metalog(self):
        """A metalog with s == 0 still yields the exact roots of M''."""
        # s == 0: M'' has roots at exactly 0.2 and 0.7
        rep = check_feasibility(
            get_engine(9, M2), jnp.array([0.0, 0, 0, 5, -0.36, 0, 0, 0.2, 1])
        )
        roots = np.asarray(rep.roots)[~np.isnan(np.asarray(rep.roots))]
        np.testing.assert_allclose(roots, [0.2, 0.7], atol=1e-9)

    def test_detects_infeasibility_near_the_edge(self):
        """A negative slope at y = 1e-7 is caught."""
        # negative-slope inflection at y = 1e-7 (below a 1e-6 root filter)
        rep = check_feasibility(get_engine(3), jnp.array([0.0, 1000.0, 1999.9996]))
        assert not bool(rep.feasible)
        np.testing.assert_allclose(np.nanmin(np.asarray(rep.roots)), 1e-7, rtol=1e-6)

    @pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
    def test_scale_invariant(self, scale):
        """Roots do not depend on the units of the coefficients."""
        rep = check_feasibility(get_engine(6, M2), FIG1_A * scale)
        roots = np.asarray(rep.roots)[~np.isnan(np.asarray(rep.roots))]
        np.testing.assert_allclose(
            roots, [0.19016242, 0.61548439, 0.93005277], atol=1e-7
        )


class TestClosedFormCones:
    """check_feasibility against the paper's closed-form feasible sets."""

    def test_matches_proposition_6_cone(self):
        """A_4 = {a2 = a3 = 0, a4 >= 0} or {a2 > 0, |a3| < 2 a2, a4 >= T(a2, a3)}."""
        rng = np.random.default_rng(0)
        n = 2000
        a2 = rng.uniform(-0.1, 1.0, n)
        a3 = a2 * rng.uniform(-2.3, 2.3, n)
        a4 = rng.uniform(-3.0, 3.0, n)
        with np.errstate(all="ignore"):
            bound = a3 * np.log((2 * a2 + a3) / (2 * a2 - a3)) - 4 * a2
        oracle = (a2 > 0) & (np.abs(a3) < 2 * a2) & (a4 >= bound)
        a = jnp.asarray(np.stack([np.zeros(n), a2, a3, a4], axis=1))
        got = jax.vmap(lambda c: check_feasibility(get_engine(4), c).feasible)(a)
        np.testing.assert_array_equal(np.asarray(got), oracle)

    def test_three_term_cone_boundary_is_theta(self):
        """A_3: a2 >= 0 and |a3| <= theta a2, theta ln((2+theta)/(2-theta)) = 4."""
        np.testing.assert_allclose(
            THETA_3 * np.log((2 + THETA_3) / (2 - THETA_3)), 4.0, rtol=1e-15
        )
        for sign in (1.0, -1.0):
            inside = jnp.array([0.0, 1.0, sign * THETA_3 * (1 - 1e-7)])
            outside = jnp.array([0.0, 1.0, sign * THETA_3 * (1 + 1e-7)])
            assert bool(check_feasibility(get_engine(3), inside).feasible)
            assert not bool(check_feasibility(get_engine(3), outside).feasible)

    def test_tail_zero_test_is_relative_to_rounding(self):
        """Proposition 5: s(0) = 1e-6 > 0 is tail feasible even when max|a| = 1e5.

        Zero tests scaled by max|a| treated this s(0) as 0 and then failed on
        s'(0) > 0. s(0) = 0 exactly with s'(0) > 0 must still be infeasible.
        """
        resolved = check_feasibility(get_engine(4), jnp.array([0.0, 1, 2 - 2e-6, 1e5]))
        assert bool(resolved.tail_feasible_zero) and bool(resolved.feasible)
        flat = check_feasibility(get_engine(4), jnp.array([0.0, 1, 2, 1e5]))
        assert not bool(flat.tail_feasible_zero) and not bool(flat.feasible)


class TestMoments:
    """Exact moments (Lemma 1, Proposition 3)."""

    @pytest.mark.parametrize(
        "k,order,a",
        [(4, TermOrder.KEELIN_2016, [22.62, 5.64, 3.19, 35.51]), (6, M2, FIG1_A)],
    )
    def test_match_quadrature(self, k, order, a):
        """Mean, variance, skewness and kurtosis agree with adaptive quadrature."""
        eng, a = get_engine(k, order), jnp.array(a)
        st = summary_stats(eng, a)
        f = lambda y: quantile(eng, a, y)
        mean = quad(f, 0, 1, limit=400)[0]
        c = [
            quad(lambda y, p=p: (f(y) - mean) ** p, 0, 1, limit=400)[0]
            for p in (2, 3, 4)
        ]
        np.testing.assert_allclose(float(st["mean"]), mean, rtol=1e-9)
        np.testing.assert_allclose(float(st["variance"]), c[0], rtol=1e-8)
        np.testing.assert_allclose(float(st["skewness"]), c[1] / c[0] ** 1.5, rtol=1e-6)
        np.testing.assert_allclose(float(st["kurtosis"]), c[2] / c[0] ** 2, rtol=1e-6)

    def test_two_term_metalog_is_logistic(self):
        """The 2-term metalog is the logistic: skewness 0 and Pearson kurtosis 4.2."""
        st = summary_stats(get_engine(2), jnp.array([3.0, 2.0]))
        np.testing.assert_allclose(float(st["mean"]), 3.0, rtol=1e-14)
        np.testing.assert_allclose(
            float(st["variance"]), 4.0 * np.pi**2 / 3, rtol=1e-14
        )
        np.testing.assert_allclose(float(st["skewness"]), 0.0, atol=1e-14)
        np.testing.assert_allclose(float(st["kurtosis"]), 4.2, rtol=1e-13)

    def test_mean_coefficients_equation5(self):
        """The gradient of the mean reproduces Equation (5)."""
        g = jax.grad(lambda a: raw_moment(get_engine(9, M2), a, 1))(jnp.ones(9))
        np.testing.assert_allclose(
            g, [1, 0, 0.5, 0, 1 / 12, 0, 1 / 12, 0, 1 / 80], atol=1e-14
        )


class TestAStar:
    """Best feasible fit a*."""

    def test_projection_qp(self):
        """The interior-point projection solves a one-constraint problem exactly."""
        z, lam = project_onto_polyhedron(
            jnp.array([1.0, 2, 3]),
            jnp.array([[1.0, 0, 0], [0, 0, 0]]),
            jnp.array([5.0, 0]),
            jnp.array([True, False]),
        )
        np.testing.assert_allclose(z, [5, 2, 3], atol=1e-10)
        np.testing.assert_allclose(lam[0], 4, atol=1e-8)

    def test_readme_example(self):
        """Reference README data: OLS is infeasible, a* matches the reference RSS."""
        res = best_feasible_fit(README_X, README_Y, 4)
        assert not bool(check_feasibility(get_engine(4), res.a_ols).feasible)
        assert bool(res.feasible) and bool(res.converged)
        np.testing.assert_allclose(
            float(res.rss_star), 0.72307, rtol=1e-4
        )  # reference code: 0.72307

    def test_paper_data(self):
        """Paper data: k=5 matches the reference; k=6 OLS is already feasible."""
        res5 = best_feasible_fit(PAPER_X, PAPER_Y, 5, order=M2)
        np.testing.assert_allclose(float(res5.rss_star), 39.381, rtol=1e-4)
        res6 = best_feasible_fit(PAPER_X, PAPER_Y, 6, order=M2)  # OLS already feasible
        assert int(res6.iterations) == 0
        np.testing.assert_allclose(res6.a_star, res6.a_ols, rtol=1e-12)

    def test_feasible_where_reference_is_not(self):
        """The reference returns an infeasible a* here; ours is feasible."""
        x = jnp.array([2.129, 3.014, 5.265, 10.774, 11.268, 21.431, 23.617, 73.921])
        y = jnp.array(
            [0.16833, 0.27694, 0.50937, 0.63406, 0.73212, 0.81683, 0.83328, 0.86514]
        )
        eng = get_engine(3)
        ref_a = jnp.array(
            [3.97529561, 12.62056867, 25.24110525]
        )  # reference find_a_star output
        assert dense_min_g(eng, ref_a) < -1.0  # negative density near y = 0.083
        res = best_feasible_fit(x, y, 3)
        assert bool(res.feasible) and dense_min_g(eng, res.a_star) > 0

    @pytest.mark.parametrize("seed", range(4))
    def test_random_fits_are_feasible_and_no_better_than_ols(self, seed):
        """Random data: certified feasible, dense-grid feasible, RSS >= OLS."""
        rng = np.random.default_rng(seed)
        n = 9
        y = jnp.array(np.sort(rng.uniform(0.02, 0.98, n)))
        x = jnp.array(np.sort(rng.lognormal(0, 1, n) * 10))
        res = best_feasible_fit(x, y, 6)
        assert bool(res.feasible) and bool(res.converged)
        assert float(res.rss_star) >= float(res.rss_ols) - 1e-9
        assert dense_min_g(get_engine(6), res.a_star) > -1e-9 * float(
            jnp.max(jnp.abs(x))
        )

    def test_violation_at_last_of_many_roots(self):
        """k=12 bimodal data: M'' has more roots than n_new and only the last is bad.

        The violation is narrower than the logit grid spacing, so only the exact
        fallback finds it; it must not be dropped when truncating to n_new cuts.
        """
        rng = np.random.default_rng(479)
        s = np.where(
            rng.random(200) < 0.6, rng.normal(3.0, 0.5, 200), rng.normal(7.0, 1.0, 200)
        )
        x = jnp.log(jnp.quantile(jnp.asarray(s), DEFAULT_Y))
        res = best_feasible_fit(x, DEFAULT_Y, 12)
        assert bool(res.converged) and bool(res.feasible)
        assert bool(check_feasibility(get_engine(12), res.a_star).feasible)

    def test_certificate_accepts_epsilon_margin_tails(self):
        """k=16 fit whose tail sits on the epsilon margin (s(1) = epsilon > 0).

        max|a| ~ 4e4 here; a zero test scaled by it rejected this valid fit.
        """
        s = lognorm(s=0.9).rvs(size=200, random_state=80)
        x = jnp.log(jnp.quantile(jnp.asarray(s), DEFAULT_Y))
        res = best_feasible_fit(x, DEFAULT_Y, 16)
        assert bool(res.converged) and bool(res.feasible)
        assert bool(check_feasibility(get_engine(16), res.a_star).feasible)
        assert dense_min_g(get_engine(16), res.a_star) > 0

    def test_full_rank_flag_proposition_2(self):
        """With n = k = 7 symmetric probabilities the Keelin basis is singular."""
        keelin = best_feasible_fit(
            SYMMETRIC_7_X, SYMMETRIC_7_Y, 7, order=TermOrder.KEELIN_2016
        )
        metalog2 = best_feasible_fit(SYMMETRIC_7_X, SYMMETRIC_7_Y, 7, order=M2)
        assert not bool(keelin.full_rank)
        assert bool(metalog2.full_rank)

    def test_vmap_over_datasets(self):
        """A vmapped fit equals per-dataset fits."""
        xs = jnp.stack([README_X, README_X * 2 + 1, README_X**1.5])
        batched = jax.vmap(lambda xx: best_feasible_fit(xx, README_Y, 4).a_star)(xs)
        for i in range(3):
            np.testing.assert_allclose(
                batched[i], best_feasible_fit(xs[i], README_Y, 4).a_star, rtol=1e-9
            )


class TestFitIntegration:
    """MetalogFitMethod.Feasible through the public fit() API."""

    @pytest.mark.parametrize(
        "bnd", [MetalogBoundedness.UNBOUNDED, MetalogBoundedness.STRICTLY_LOWER_BOUND]
    )
    def test_feasible_method_repairs_ols(self, bnd):
        """OLS raises on invalid PDFs; Feasible returns a valid metalog."""
        data = MetalogInputData.from_values(
            README_X, README_Y, precomputed_quantiles=True
        )

        def params(m):
            return MetalogParameters(
                boundedness=bnd, method=m, lower_bound=0.0, upper_bound=0.0, num_terms=4
            )

        with pytest.raises(Exception, match="feasibility certificate"):
            fit(data, params(MetalogFitMethod.OLS))
        m = fit(data, params(MetalogFitMethod.Feasible))
        assert bool(check_feasibility(get_engine(4), m.a).feasible)
        assert float(jnp.min(m.pdf(jnp.linspace(1e-6, 1 - 1e-6, 10001)))) > 0

    @pytest.mark.parametrize(
        "method", [MetalogFitMethod.OLS, MetalogFitMethod.Feasible]
    )
    def test_rank_deficient_basis_raises(self, method):
        """Proposition 2: 7 symmetric percentiles and 7 terms in the 2016 order.

        The basis has no unique fit there; the default Metalog 2.0 order's does.
        """
        data = MetalogInputData.from_values(
            SYMMETRIC_7_X, SYMMETRIC_7_Y, precomputed_quantiles=True
        )
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=method,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=7,
            term_order=TermOrder.KEELIN_2016,
        )
        with pytest.raises(Exception, match="rank deficient"):
            fit(data, params)
        # six terms on the same percentiles are identifiable
        fit(data, params.replace(num_terms=6, method=MetalogFitMethod.Feasible))

    def test_uncertified_feasible_fit_raises(self, monkeypatch):
        """fit() raises instead of returning an uncertified Feasible result."""
        import metalog_jax.feasibility.a_star as a_star

        solve = a_star._solve
        monkeypatch.setattr(
            a_star,
            "_solve",
            lambda *args: solve(*args).replace(feasible=jnp.array(False)),
        )
        data = MetalogInputData.from_values(
            README_X, README_Y, precomputed_quantiles=True
        )
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.Feasible,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=4,
        )
        with pytest.raises(Exception, match="could not certify"):
            fit(data, params)

    def test_near_zero_density_survives_float32_probabilities(self):
        """A valid 12-term fit whose density nearly touches zero passes fit().

        pdf() evaluates the basis in float64 even for float32 probabilities;
        evaluating it in float32 flipped the sign of the true (positive) density.
        """
        rng = np.random.default_rng(3174)
        s = np.where(
            rng.random(200) < 0.6, rng.normal(3.0, 0.5, 200), rng.normal(7.0, 1.0, 200)
        )
        data = MetalogInputData.from_values(jnp.asarray(s), DEFAULT_Y, False)
        params = MetalogParameters(
            boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
            method=MetalogFitMethod.Feasible,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=12,
        )
        m = fit(data, params)
        assert bool(check_feasibility(get_engine(12), m.a).feasible)
        y32 = DEFAULT_Y.astype(jnp.float32)
        np.testing.assert_allclose(
            m.pdf(y32), m.pdf(y32.astype(jnp.float64)), rtol=1e-12
        )


class TestPaperExamples:
    """Worked examples of Baucells et al. (2025), Section 4.7 and footnote 4."""

    def test_section_4_7_five_metalog(self):
        """k=5 best fit: s(0) = s(1) = 0, M = 24.47 + 45.75 x + 13.42 x^2.

        The paper truncates a1 (24.4762); its support (4.955, 50.71) confirms it.
        """
        a = best_feasible_fit(PAPER_X, PAPER_Y, 5, order=M2).a_star
        np.testing.assert_allclose(a[1:3], 0.0, atol=1e-3)
        np.testing.assert_allclose(
            a[jnp.array([0, 3, 4])], [24.47, 45.75, 13.42], atol=0.01
        )
        np.testing.assert_allclose(a[0] - 0.5 * a[3] + 0.25 * a[4], 4.955, atol=1e-3)
        np.testing.assert_allclose(a[0] + 0.5 * a[3] + 0.25 * a[4], 50.71, atol=5e-3)

    def test_section_4_7_seven_metalog(self):
        """k=7 (Metalog 2.0 terms): three modes, binding at y = 0.0001943 and 0.846039."""
        res = best_feasible_fit(PAPER_X, PAPER_Y, 7, order=M2)
        rep = check_feasibility(get_engine(7, M2), res.a_star)
        modes = np.asarray(rep.roots)[np.asarray(rep.is_mode)]
        slopes = np.asarray(rep.slopes)[np.asarray(rep.is_mode)]
        assert bool(res.feasible) and modes.shape == (3,)
        np.testing.assert_allclose(modes[[0, 2]], [0.0001943, 0.846039], rtol=1e-2)
        assert slopes[2] < 1e-3 * slopes[1]  # binding: density far above the others

    def test_footnote_4_three_metalog(self):
        """k=3 closed form: the solver's a*(epsilon) converges to it as epsilon -> 0."""
        rng = np.random.default_rng(1)
        checked = 0
        while checked < 10:
            y = jnp.sort(jnp.asarray(rng.uniform(0.02, 0.98, 12)))
            x = jnp.sort(jnp.asarray(rng.lognormal(0.0, rng.uniform(0.5, 2.0), 12)))
            Y = design_matrix(get_engine(3), y)
            H = Y.T @ Y
            a_ols = jnp.linalg.solve(H, Y.T @ x)
            a2, a3 = float(a_ols[1]), float(a_ols[2])
            if -THETA_3 * a2 <= a3 <= THETA_3 * a2:
                continue
            C = jnp.array([[0.0, 1.0, -1 / THETA_3 if a3 > 0 else 1 / THETA_3]])
            Hi = jnp.linalg.inv(H)
            ref = a_ols - Hi @ C.T @ jnp.linalg.inv(C @ Hi @ C.T) @ (C @ a_ols)
            got = best_feasible_fit(x, y, 3, epsilon=1e-10).a_star
            np.testing.assert_allclose(
                got, ref, rtol=1e-7, atol=1e-7 * float(jnp.max(jnp.abs(ref)))
            )
            checked += 1


class TestModes:
    """Metalog.mode: exact (Algorithm 1) for unbounded metalogs."""

    @staticmethod
    def _metalog(a):
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            method=MetalogFitMethod.Feasible,
            lower_bound=0.0,
            upper_bound=0.0,
            num_terms=int(a.shape[0]),
        )
        return Metalog(metalog_params=params, a=jnp.asarray(a, jnp.float64))

    def test_logistic_mode_is_a1(self):
        """The 2-metalog is the logistic, whose mode is its median a1."""
        np.testing.assert_allclose(
            float(self._metalog(jnp.array([3.0, 2.0])).mode), 3.0, rtol=1e-12
        )

    def test_figure1_bimodal_mode_matches_dense_grid(self):
        """Figure 1's 6-metalog: the taller of its two modes (the right one)."""
        m = self._metalog(FIG1_A)
        u = jnp.linspace(-8.0, 8.0, 400_001)
        g = jax.vmap(lambda uu: feasibility_function(get_engine(6), FIG1_A, uu))(u)
        w = jax.nn.sigmoid(u) * jax.nn.sigmoid(-u)
        y_best = float(jax.nn.sigmoid(u[jnp.argmin(g / w)]))
        assert y_best > 0.5  # the right-hand peak is the taller one
        np.testing.assert_allclose(
            float(m.mode), quantile(get_engine(6), FIG1_A, y_best), rtol=1e-6
        )

    def test_binding_mode_below_the_grid(self):
        """A Feasible fit whose highest-density mode sits at y ~ 3.5e-5.

        The old grid (y >= 0.001) returned a lower mode far from it.
        """
        s = lognorm(s=0.9).rvs(size=200, random_state=210)
        x = jnp.log(jnp.quantile(jnp.asarray(s), DEFAULT_Y))
        a = best_feasible_fit(x, DEFAULT_Y, 10).a_star
        m = self._metalog(a)
        xm, ym, found = highest_mode(get_engine(10), a)
        assert bool(found) and float(ym) < 1e-3
        np.testing.assert_allclose(float(m.mode), float(xm), rtol=1e-12)
        assert float(m.pdf(jnp.array([float(ym)]))[0]) > float(
            jnp.max(m.pdf(DEFAULT_Y_FULL))
        )


class TestMetalogMomentProperties:
    """Metalog moment properties: closed form when unbounded, quadrature when bounded."""

    X = jnp.array([2.1, 3.5, 4.2, 5.8, 6.1, 7.3, 8.9, 12.4, 15.2, 18.7])

    @staticmethod
    def _by_quadrature(m, lim=30.0, n=60001):
        """Mean, variance, skewness, kurtosis by the trapezoid rule in u = logit(y).

        With y = sigmoid(u), dy = y(1-y) du and the integrand decays like
        exp(-|u|), so the rule converges very fast; only ``ppf`` is used.
        """
        u = np.linspace(-lim, lim, n)
        w = np.exp(-np.logaddexp(0, -u) - np.logaddexp(0, u))
        q = np.asarray(m.ppf(jnp.asarray(1 / (1 + np.exp(-u)))), dtype=np.float64)
        h = u[1] - u[0]
        mean = h * np.sum(q * w)
        c = q - mean
        var = h * np.sum(c**2 * w)
        return mean, var, h * np.sum(c**3 * w) / var**1.5, h * np.sum(c**4 * w) / var**2

    @staticmethod
    def _assert_moments(m, ref, rtol=1e-9):
        mean, var, skew, kurt = ref
        np.testing.assert_allclose(float(m.mean), mean, rtol=rtol)
        np.testing.assert_allclose(float(m.var), var, rtol=rtol)
        np.testing.assert_allclose(float(m.std), np.sqrt(var), rtol=rtol)
        np.testing.assert_allclose(float(m.skewness), skew, rtol=100 * rtol, atol=1e-10)
        np.testing.assert_allclose(float(m.kurtosis), kurt, rtol=100 * rtol)

    @pytest.mark.parametrize(
        "k,method", [(3, MetalogFitMethod.OLS), (5, MetalogFitMethod.Feasible)]
    )
    def test_unbounded_moments_are_exact(self, k, method):
        """Unbounded mean/var/std/skewness/kurtosis agree with quadrature of the quantile function."""
        data = MetalogInputData.from_values(
            self.X, DEFAULT_Y, precomputed_quantiles=False
        )
        m = fit(
            data,
            MetalogParameters(
                boundedness=MetalogBoundedness.UNBOUNDED,
                method=method,
                lower_bound=0.0,
                upper_bound=0.0,
                num_terms=k,
            ),
        )
        self._assert_moments(m, self._by_quadrature(m))

    def test_unbounded_spt_moments_are_exact(self):
        """The 3-term SPT metalog shares the basis, so its moments are exact too."""
        from metalog_jax.base import SPTMetalogParameters
        from metalog_jax.metalog import fit_spt_metalog

        params = SPTMetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            lower_bound=0.0,
            upper_bound=0.0,
            alpha=0.1,
        )
        m = fit_spt_metalog(self.X, params)
        self._assert_moments(m, self._by_quadrature(m))

    @pytest.mark.parametrize(
        "boundedness,upper,method",
        [
            (MetalogBoundedness.STRICTLY_LOWER_BOUND, 0.0, MetalogFitMethod.OLS),
            (MetalogBoundedness.STRICTLY_UPPER_BOUND, 30.0, MetalogFitMethod.Feasible),
            (MetalogBoundedness.BOUNDED, 30.0, MetalogFitMethod.Feasible),
        ],
    )
    def test_bounded_moments_match_quadrature(self, boundedness, upper, method):
        """Regression test: bounded moments are integrals, not draws.

        They averaged 20,000 draws from a 9,990-point table, which biased them
        (0.31% for a lognormal fit). The tails of these fits are light, s = 0.04
        to 0.12 at their open ends, so the trapezoid reference truncated at
        |logit(y)| = 30 is accurate to about 1e-10.
        """
        data = MetalogInputData.from_values(
            self.X, DEFAULT_Y, precomputed_quantiles=False
        )
        m = fit(
            data,
            MetalogParameters(
                boundedness=boundedness,
                method=method,
                lower_bound=0.0,
                upper_bound=upper,
                num_terms=4,
            ),
        )
        self._assert_moments(m, self._by_quadrature(m))


def _quantile_batch(n, num_samples=200):
    """Quantiles at DEFAULT_Y of lognormal samples: 9-term fits need 0 to 7 iterations."""
    return jnp.asarray(
        np.stack(
            [
                np.quantile(
                    np.random.default_rng(j).lognormal(1, 0.9, num_samples),
                    np.asarray(DEFAULT_Y),
                )
                for j in range(n)
            ]
        )
    )


class TestSolveBatch:
    """solve_batch gives vmap(best_feasible_fit)'s fits, after triage and in rounds."""

    K = 9
    ENGINE = get_engine(K)
    X = _quantile_batch(32)
    Y = design_matrix(ENGINE, DEFAULT_Y)
    REFERENCE = jax.vmap(lambda x: best_feasible_fit(x, DEFAULT_Y, num_terms=9))(X)
    BATCH = solve_batch(ENGINE, Y, X, shared=True)

    def assert_close(self, actual, expected):
        """Each fit agrees to 1e-7 of its largest coefficient.

        The exchange method's interior-point projection amplifies rounding about
        ten-million-fold: perturbing these quantiles by 1e-15 moves the coefficients
        by up to 9e-9 of each fit's largest. A different batch, compilation or CPU
        rounds differently, so the fits agree to that precision, not bit for bit.
        Iteration counts and certificates don't change, and are compared exactly.
        """
        actual, expected = np.asarray(actual), np.asarray(expected)
        scale = np.max(np.abs(expected), axis=-1)
        error = np.max(np.abs(actual - expected), axis=-1) / scale
        assert error.max() < 1e-7, error.max()

    def test_batch_mixes_triaged_and_solved_fits(self):
        """Some OLS fits are feasible, and some fits need more than one round."""
        iterations = np.asarray(self.REFERENCE.iterations)
        assert (iterations == 0).any() and (iterations > 2).any()

    def test_matches_best_feasible_fit(self):
        """Coefficients, iteration counts and certificates match the one-by-one fits."""
        self.assert_close(self.BATCH.a_star, self.REFERENCE.a_star)
        np.testing.assert_array_equal(self.BATCH.iterations, self.REFERENCE.iterations)
        assert bool(jnp.all(self.BATCH.feasible)) and bool(
            jnp.all(self.REFERENCE.feasible)
        )

    def test_triaged_fits_are_their_ols_fits(self):
        """A fit that needs no iteration is its OLS fit."""
        triaged = np.asarray(self.REFERENCE.iterations) == 0
        self.assert_close(self.BATCH.a_star[triaged], self.REFERENCE.a_ols[triaged])

    def test_per_dataset_design_matches_shared(self):
        """One design matrix per dataset gives the shared design's fits."""
        per_dataset = jnp.broadcast_to(self.Y, (self.X.shape[0], *self.Y.shape))
        result = solve_batch(self.ENGINE, per_dataset, self.X, shared=False)
        self.assert_close(result.a_star, self.BATCH.a_star)
        np.testing.assert_array_equal(result.iterations, self.BATCH.iterations)

    def test_jit_runs_one_round(self):
        """Under jit there's no compaction: one round gives vmap's fits."""
        result = jax.jit(lambda x: solve_batch(self.ENGINE, self.Y, x, shared=True))(
            self.X
        )
        self.assert_close(result.a_star, self.REFERENCE.a_star)
        np.testing.assert_array_equal(result.iterations, self.REFERENCE.iterations)
        assert bool(jnp.all(result.feasible))

    @pytest.mark.parametrize("chunk_size", [1, 8, 64, 256, 4096])
    def test_chunk_sizes(self, chunk_size):
        """Chunks cover the fits in order, in a fixed set of sizes, padding the last."""
        smallest = min(_Rounds.MIN.value, chunk_size)
        ladder = {smallest << b for b in range((chunk_size // smallest).bit_length())}
        for n in {
            *range(1, 3 * _Rounds.MIN.value),
            *range(chunk_size - 2, chunk_size + 3),
            3 * chunk_size + 100,
            5 * chunk_size - 1,
        }:
            if n < 1:
                continue
            index = np.arange(n)
            parts = list(_chunks(index, chunk_size))
            np.testing.assert_array_equal(np.concatenate([p for p, _ in parts]), index)
            assert {size for _, size in parts} <= ladder
            assert all(part.size == size for part, size in parts[:-1])
            assert 0 <= parts[-1][1] - parts[-1][0].size < smallest
            assert sum(size == chunk_size for _, size in parts) >= n // chunk_size

    def test_small_chunks_match_one_chunk(self):
        """Solving in many padded chunks changes no fit."""
        result = solve_batch(self.ENGINE, self.Y, self.X, shared=True, chunk_size=8)
        self.assert_close(result.a_star, self.BATCH.a_star)
        np.testing.assert_array_equal(result.iterations, self.BATCH.iterations)
        np.testing.assert_array_equal(result.feasible, self.BATCH.feasible)

    @pytest.mark.parametrize("chunk_size", [0, -4, 3, 100, 2.0, True])
    def test_chunk_size_must_be_a_power_of_two(self, chunk_size):
        """A chunk_size that isn't a power of two raises before any work."""
        with pytest.raises(ValueError, match="chunk_size"):
            solve_batch(self.ENGINE, self.Y, self.X, shared=True, chunk_size=chunk_size)

    def test_new_data_compiles_nothing(self):
        """Batches of one shape compile the solver once, whatever their data.

        Each batch sends a different number of fits, more than one chunk, to the
        rounds, and their numbers shrink differently from round to round.
        """
        X = _quantile_batch(450)
        batches = [X[150 * b : 150 * (b + 1)] for b in range(3)]
        solve_batch(self.ENGINE, self.Y, batches[0], shared=True, chunk_size=64)
        compiled = _run_round._cache_size(), _certify_rows._cache_size()
        for batch in batches[1:]:
            result = solve_batch(self.ENGINE, self.Y, batch, shared=True, chunk_size=64)
            assert int(jnp.sum(result.iterations > 0)) > 64
        assert (_run_round._cache_size(), _certify_rows._cache_size()) == compiled

    def test_batch_smaller_than_a_round(self):
        """Fewer fits than the smallest chunk are padded, which changes no fit."""
        assert self.X.shape[0] < _Rounds.MIN.value
        few = solve_batch(self.ENGINE, self.Y, self.X[:3], shared=True)
        self.assert_close(few.a_star, self.BATCH.a_star[:3])
        np.testing.assert_array_equal(few.iterations, self.BATCH.iterations[:3])


def _best_feasible_fit(x, y, order):
    """A 7-term best_feasible_fit of one dataset."""
    return best_feasible_fit(x, y, num_terms=7, order=order)


def _fit_feasible(x, y, order):
    """A 7-term fit_feasible of one dataset."""
    return fit_feasible(design_matrix(get_engine(7, order), y), x, order)


def _solve_batch_shared(x, y, order):
    """A 7-term solve_batch whose datasets share their levels."""
    engine = get_engine(7, order)
    return solve_batch(engine, design_matrix(engine, y), x, shared=True)


def _solve_batch_separate(x, y, order):
    """A 7-term solve_batch with one row of levels per dataset."""
    engine = get_engine(7, order)
    designs = jax.vmap(lambda levels: design_matrix(engine, levels))(y)
    return solve_batch(engine, designs, x, shared=False)


@dataclasses.dataclass(frozen=True)
class _Solver:
    """A solver to call checked.

    Attributes:
        fit: The call, from quantiles, levels and a term order.
        takes_batch: Whether one call fits a batch of datasets.
        separate_levels: Whether each dataset has its own levels.
    """

    fit: Callable
    takes_batch: bool = False
    separate_levels: bool = False


_SOLVERS = {
    "best_feasible_fit": _Solver(_best_feasible_fit),
    "fit_feasible": _Solver(_fit_feasible),
    "solve_batch_shared": _Solver(_solve_batch_shared, takes_batch=True),
    "solve_batch_separate": _Solver(
        _solve_batch_separate, takes_batch=True, separate_levels=True
    ),
}
_CHECKED_SOLVER_CASES = tuple(
    (
        f"{name}_{'vectorized' if vectorized else 'alone'}_{transform.__name__}"
        f"_{order.name.lower()}",
        solver,
        vectorized,
        transform,
        order,
    )
    for (name, solver), vectorized, transform, order in itertools.product(
        _SOLVERS.items(),
        (False, True),
        (checked, checked_inside_jit, checked_per_member),
        TermOrder,
    )
    # The term order changes the basis, not the solver's loop, so the 2016 order is
    # compiled in the documented order of the transforms only
    if order == M2 or transform is checked
)


class CheckedSolverTest(parameterized.TestCase):
    """The Feasible solvers in a checked, compiled call, against the direct call."""

    # Eight datasets, ordered so that the first two need different numbers of
    # iterations: 5 and 0 in the paper's term order, 1 and 0 in the 2016 order. Seven
    # terms are the fewest for which the two orders differ.
    QUANTILES = comparison_data(MetalogBoundedness.UNBOUNDED, 8)[
        jnp.array([3, 5, 4, 6, 0, 1, 2, 7])
    ]

    def _data(self, batch_axes, separate_levels):
        """Quantiles with this many batch axes of length 2, and their levels."""
        x, y = self.QUANTILES, DEFAULT_Y
        if separate_levels:
            # Neighbors take alternate levels, so that no two in a batch share them
            starts = jnp.arange(8) % 2
            index = starts[:, None] + jnp.arange(0, DEFAULT_Y.size - 1, 2)
            x, y = jnp.take_along_axis(x, index, axis=1), DEFAULT_Y[index]
        # The three axes hold all eight datasets, and fewer axes the first of them
        first = (0,) * (3 - batch_axes)
        x = x.reshape(2, 2, 2, -1)[first]
        return x, y.reshape(2, 2, 2, -1)[first] if separate_levels else y

    def _assert_matches_direct(self, function, outcome, x, y, order):
        """Assert that a checked call's outcome is the direct call's for the same data."""
        direct, result = assert_same_report(function, lambda *_: outcome, x, y)
        reported = message_of(outcome[0])
        bad = np.isnan(x).any(axis=-1)
        if hasattr(result, "feasible"):
            self.assertIsNone(reported)
            np.testing.assert_array_equal(result.feasible, ~bad)
        else:
            self.assertEqual(reported, NOT_CERTIFIED_MESSAGE if bad.any() else None)
        # A call that raises has no result to compare
        if direct is not None:
            assert_equivalent(direct, result, x, y, term_order=order)

    @parameterized.named_parameters(
        ("metalog_2", TermOrder.METALOG_2), ("keelin_2016", TermOrder.KEELIN_2016)
    )
    def test_neighbors_finish_at_different_times(self, order):
        """One dataset of the first batch needs no iteration, and the other some."""
        x, y = self._data(1, separate_levels=False)
        slow, ready = (_best_feasible_fit(row, y, order).iterations for row in x)
        self.assertGreater(slow, 0)
        self.assertEqual(ready, 0)

    @parameterized.named_parameters(*_CHECKED_SOLVER_CASES)
    def test_matches_direct_call(self, solver, vectorized, transform, order):
        """Good data gives the direct fits, and a NaN dataset the direct report."""

        def function(x, y):
            return solver.fit(x, y, order)

        axes = (0, 0 if solver.separate_levels else None)
        if vectorized:
            function = jax.vmap(function, in_axes=axes)
        per_member = transform is checked_per_member
        compiled = transform(function, **({"in_axes": axes} if per_member else {}))
        x, y = self._data(
            solver.takes_batch + vectorized + per_member, solver.separate_levels
        )
        last_dataset = (-1,) * (x.ndim - 1)
        # The same shapes, so the second call reuses the first one's compilation
        for data in (x, x.at[(*last_dataset, 0)].set(jnp.nan)):
            outcome = compiled(data, y)
            if not per_member:
                self._assert_matches_direct(function, outcome, data, y, order)
                continue
            for i in range(2):
                levels = y[i] if solver.separate_levels else y
                self._assert_matches_direct(
                    function, member(outcome, i), data[i], levels, order
                )


class CompiledShapesTest(absltest.TestCase):
    """How many shapes of the exchange loop direct batches of different sizes compile."""

    def test_batches_of_three_sizes_compile_three_shapes(self):
        """The rounds of every batch are padded to 64, 128 or 256 fits."""
        # The count depends on how many fits need the exchange loop. With 6 terms, 6,
        # 72 and 220 do, so each batch starts with a round of another size. With 3, 4, 5
        # or 7 terms, fewer do, and the three batches use only two of the sizes.
        engine = get_engine(6)
        levels = design_matrix(engine, DEFAULT_Y)
        x = comparison_data(MetalogBoundedness.UNBOUNDED, 300)
        _run_round.clear_cache()
        for count in (8, 100, 300):
            solve_batch(engine, levels, x[:count], shared=True)
        self.assertEqual(_run_round._cache_size(), 3)


def test_standalone_import_uses_float64():
    """Importing only metalog_jax.feasibility must still run in float64.

    64-bit mode used to be enabled only by metalog_jax.utils, so this path ran the
    solver and its certificate in float32 (below the tolerances they rely on).
    """
    code = (
        "import jax, jax.numpy as jnp, metalog_jax.feasibility as f; "
        "r = f.best_feasible_fit(jnp.array([1.0, 2, 4, 8, 12]), "
        "jnp.array([0.1, 0.3, 0.5, 0.7, 0.9]), 4); "
        "print(jax.config.jax_enable_x64, r.a_star.dtype)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    assert out == ["True", "float64"]


class OverflowTest(absltest.TestCase):
    """Data so large that a fit's coefficients overflow float64."""

    def test_a_fit_that_overflows_is_not_certified(self):
        """The solver certifies the scaled fit, which is finite, so it must look twice."""
        y = np.array([0.4, 0.45, 0.5, 0.55, 0.6])
        x = np.array([-1.7e308, -0.7e308, 0.0, 0.8e308, 1.7e308])
        engine = get_engine(3)
        Y = design_matrix(engine, y)

        def batch(x: jax.Array) -> BatchFitResult:
            return solve_batch(engine, Y, x[None], shared=True)

        # name: the fit's coefficients and its mark
        results = {
            "alone": best_feasible_fit(x, y, 3),
            "batch": batch(jnp.asarray(x)),
            "compiled batch": jax.jit(batch)(x),
        }
        for name, result in results.items():
            with self.subTest(name):
                self.assertTrue(np.any(np.isinf(result.a_star)))
                self.assertFalse(np.any(result.feasible))
