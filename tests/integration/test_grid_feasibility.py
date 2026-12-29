# Copyright: Travis Jefferies 2026
"""Regression tests: grids mark infeasible fits, and selection skips them."""

import functools
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify

from metalog_jax import grid_search
from metalog_jax.base import (
    MetalogBase,
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
)
from metalog_jax.feasibility import check_feasibility, fit_feasible, get_engine
from metalog_jax.feasibility.a_star import solve_batch
from metalog_jax.grid_search import (
    extract_best_from_grid,
    find_best_config,
    fit_grid,
)
from metalog_jax.metalog import GridResult, Metalog, fit
from metalog_jax.utils import DEFAULT_Y, ks_distance
from tests.integration import checked_calls

UNBOUNDED = MetalogBoundedness.UNBOUNDED


def quantiles(samples):
    """Return the samples' quantiles at DEFAULT_Y."""
    return MetalogInputData.from_values(jnp.asarray(samples), DEFAULT_Y, False).x


def params(method, num_terms, boundedness=UNBOUNDED, lower=0.0, upper=0.0):
    """Return MetalogParameters for a grid."""
    return MetalogParameters(
        boundedness=boundedness,
        method=method,
        lower_bound=lower,
        upper_bound=upper,
        num_terms=num_terms,
    )


def certified(a, num_terms):
    """Whether check_feasibility certifies the first num_terms coefficients."""
    return bool(check_feasibility(get_engine(num_terms), a[:num_terms]).feasible)


class GridFeasibilityTest(parameterized.TestCase):
    """Every grid marks which fits are valid distributions."""

    # The issue's batch: dataset 1's 9-term OLS fit is infeasible, the rest are fine
    GOOD = quantiles(np.random.default_rng(0).normal(size=500))
    BAD = quantiles(np.random.default_rng(0).lognormal(1, 0.5, 200))
    X = jnp.stack([GOOD, BAD, GOOD])
    Y = jnp.stack([DEFAULT_Y] * 3)
    OLS = params(MetalogFitMethod.OLS, 9)
    TERMS = (5, 9)
    EXPECTED = ((True, True), (True, False), (True, True))

    # Quantiles of 3-term metalogs: |a3| / a2 = 1.7 is past THETA_3 = 1.667, so an
    # unpenalized Lasso fit is infeasible and larger penalties shrink it back. The
    # exact Lasso fit at 1.0 has |a3| / a2 = 0.98 (scikit-learn's Lasso agrees);
    # at 10.0 both slopes are 0, a constant that check_feasibility accepts.
    LOGIT = jnp.log(DEFAULT_Y / (1 - DEFAULT_Y))
    LASSO_GOOD = 10 + 2 * LOGIT + 1.0 * (DEFAULT_Y - 0.5) * LOGIT
    LASSO_BAD = 10 + 2 * LOGIT + 3.4 * (DEFAULT_Y - 0.5) * LOGIT
    LASSO = params(MetalogFitMethod.Lasso, 3)
    L1 = jnp.array([0.0, 1.0, 3.0, 10.0])
    LASSO_EXPECTED = ((True, True, True, True), (False, True, True, True))

    def assert_feasible_is_certified(self, result, num_terms):
        """Check feasible against check_feasibility of each fit's own terms."""
        a = np.asarray(result.metalog.a).reshape(-1, result.metalog.a.shape[-1])
        terms = np.broadcast_to(num_terms, result.feasible.shape).reshape(-1)
        expected = [
            certified(jnp.asarray(a_i), int(k)) for a_i, k in zip(a, terms, strict=True)
        ]
        self.assertEqual(np.asarray(result.feasible).reshape(-1).tolist(), expected)

    def test_term_count_grids(self):
        """Term-count grids mark dataset 1's 9-term fit infeasible."""
        terms = list(self.TERMS)
        result = fit_grid(self.X, self.Y, self.OLS, num_terms=terms)
        self.assertEqual(result.feasible.tolist(), [list(row) for row in self.EXPECTED])
        self.assert_feasible_is_certified(result, np.array(self.TERMS))
        result = fit_grid(self.BAD, DEFAULT_Y, self.OLS, num_terms=terms)
        self.assertEqual(result.feasible.tolist(), [True, False])
        self.assert_feasible_is_certified(result, np.array(self.TERMS))

    def test_full_grid(self):
        """A full grid marks the unpenalized fits of the infeasible metalog."""
        x = jnp.stack([self.LASSO_GOOD, self.LASSO_BAD])
        y = jnp.stack([DEFAULT_Y] * 2)
        result = fit_grid(x, y, self.LASSO, l1_penalties=self.L1, num_terms=[3, 5])
        self.assertEqual(result.feasible.shape, (2, 4, 2))
        self.assertEqual(
            result.feasible[:, :, 0].tolist(),
            [list(row) for row in self.LASSO_EXPECTED],
        )
        self.assert_feasible_is_certified(result, np.array([3, 5]))

    def test_fit_grid_without_axes(self):
        """A single fit has a scalar feasible flag."""
        bad = fit_grid(self.BAD, DEFAULT_Y, self.OLS)
        good = fit_grid(self.GOOD, DEFAULT_Y, self.OLS)
        self.assertEqual(
            (bad.feasible.shape, bool(bad.feasible), bool(good.feasible)),
            ((), False, True),
        )

    @parameterized.parameters(
        MetalogBoundedness.STRICTLY_LOWER_BOUND,
        MetalogBoundedness.STRICTLY_UPPER_BOUND,
        MetalogBoundedness.BOUNDED,
    )
    def test_bounded_grids(self, boundedness):
        """Feasibility of the unbounded M(y) decides every boundedness type."""
        p = params(MetalogFitMethod.OLS, 9, boundedness, 0.0, 30.0)
        terms = [3, 5, 7, 9]
        result = fit_grid(self.BAD, DEFAULT_Y, p, num_terms=terms)
        self.assert_feasible_is_certified(result, np.array(terms))
        # The 7-term fit is feasible in the default Metalog 2.0 order (not in 2016's)
        self.assertEqual(result.feasible.tolist(), [True, True, True, False])


class OnInfeasibleTest(parameterized.TestCase):
    """Grids flag infeasible fits by default, or raise for them."""

    X, Y, OLS = GridFeasibilityTest.X, GridFeasibilityTest.Y, GridFeasibilityTest.OLS
    LASSO, L1 = GridFeasibilityTest.LASSO, GridFeasibilityTest.L1
    LASSO_X = jnp.stack([GridFeasibilityTest.LASSO_GOOD, GridFeasibilityTest.LASSO_BAD])
    LASSO_EXPECTED = GridFeasibilityTest.LASSO_EXPECTED

    def grids(self, **on_infeasible):
        """Run three grids, each with an infeasible fit, passing on_infeasible."""
        y = jnp.stack([DEFAULT_Y] * 2)
        return {
            "datasets": lambda: fit_grid(self.X, self.Y, self.OLS, **on_infeasible),
            "penalties": lambda: fit_grid(
                self.LASSO_X[1],
                DEFAULT_Y,
                self.LASSO,
                l1_penalties=self.L1,
                **on_infeasible,
            ),
            "datasets x penalties": lambda: fit_grid(
                self.LASSO_X, y, self.LASSO, l1_penalties=self.L1, **on_infeasible
            ),
        }

    @parameterized.parameters({}, {"on_infeasible": "flag"})
    def test_flag_returns_every_fit(self, **on_infeasible):
        """By default, or with 'flag', every fit returns with the infeasible marked."""
        expected = {
            "datasets": [True, False, True],
            "penalties": list(self.LASSO_EXPECTED[1]),
            "datasets x penalties": [list(row) for row in self.LASSO_EXPECTED],
        }
        for name, run in self.grids(**on_infeasible).items():
            with self.subTest(grid=name):
                self.assertEqual(run().feasible.tolist(), expected[name])

    def test_raise_names_the_infeasible_fits(self):
        """'raise' raises one error for the grid, showing the feasibility mask."""
        masks = {
            "datasets": r"\[ True False  True\]",
            "penalties": r"\[False  True  True  True\]",
            "datasets x penalties": r"\[\[ True  True  True  True\]\s+\[False  True  True  True\]\]",
        }
        for name, run in self.grids(on_infeasible="raise").items():
            with self.subTest(grid=name):
                with self.assertRaisesRegex(
                    checkify.JaxRuntimeError, "feasible = " + masks[name]
                ):
                    run()

    def test_raise_is_a_value_error(self):
        """checkify.JaxRuntimeError is a ValueError, as before."""
        with self.assertRaises(ValueError):
            self.grids(on_infeasible="raise")["datasets"]()

    def test_feasible_batches_still_return(self):
        """With every fit feasible, 'raise' returns, all marked feasible."""
        x = jnp.stack([GridFeasibilityTest.GOOD] * 2)
        result = fit_grid(x, self.Y[:2], self.OLS, on_infeasible="raise")
        self.assertEqual(result.feasible.tolist(), [True, True])

    def test_flag_keeps_the_fits(self):
        """A flagged infeasible fit is still the least-squares fit."""
        flagged = fit_grid(self.X, self.Y, self.OLS)
        design = np.asarray(MetalogBase._get_target(DEFAULT_Y, 9))
        expected = np.linalg.lstsq(design, np.asarray(GridFeasibilityTest.BAD))[0]
        self.assertFalse(bool(flagged.feasible[1]))
        np.testing.assert_allclose(
            flagged.metalog.a[1], expected, rtol=1e-8, atol=1e-10
        )

    def test_feasible_method_fits_are_feasible(self):
        """MetalogFitMethod.Feasible fits of the same batch are all valid."""
        feasible = params(MetalogFitMethod.Feasible, 9)
        result = fit_grid(
            self.X, self.Y, feasible, num_terms=[5, 9], on_infeasible="raise"
        )
        self.assertEqual(result.feasible.tolist(), [[True, True]] * 3)

    @parameterized.parameters("warn", None, True)
    def test_invalid_option_raises(self, on_infeasible):
        """on_infeasible must be 'raise' or 'flag', checked before fitting."""
        for name, run in self.grids(on_infeasible=on_infeasible).items():
            with self.subTest(grid=name):
                with self.assertRaisesRegex(
                    ValueError, "on_infeasible must be 'raise' or 'flag'"
                ):
                    run()


class FeasibleSelectionTest(absltest.TestCase):
    """find_best_config and extract_best_from_grid skip infeasible fits."""

    def setUp(self):
        """Fit the issue's grid, and the same batch's 9-term fits."""
        super().setUp()
        g = GridFeasibilityTest
        self.grid = fit_grid(g.X, g.Y, g.OLS, num_terms=list(g.TERMS))
        self.flagged = fit_grid(g.X, g.Y, g.OLS)

    def test_extract_best_skips_the_infeasible_fit(self):
        """Dataset 1's best is its 5-term fit, though the 9-term fit has a lower KS."""
        self.assertLess(float(self.grid.ks_dist[1, 1]), float(self.grid.ks_dist[1, 0]))
        best = extract_best_from_grid(self.grid, 1)
        self.assertTrue(bool(best.feasible))
        self.assertAlmostEqual(float(best.ks_dist), float(self.grid.ks_dist[1, 0]))
        self.assertAlmostEqual(float(best.ks_dist), 0.0476, places=4)
        np.testing.assert_array_equal(best.metalog.a, self.grid.metalog.a[1, 0])
        # The selected fit is usable
        model = Metalog(GridFeasibilityTest.OLS, best.metalog.a)
        self.assertTrue(bool(jnp.isfinite(model.ppf(jnp.array([0.5]))[0])))

    def test_extract_best_keeps_feasible_lower_ks(self):
        """Datasets whose best fit is feasible keep it."""
        for i in (0, 2):
            best = extract_best_from_grid(self.grid, i)
            self.assertAlmostEqual(float(best.ks_dist), float(self.grid.ks_dist[i, 1]))

    def test_extract_best_raises_when_no_fit_is_feasible(self):
        """A dataset with no feasible fit raises a ValueError naming it."""
        with self.assertRaisesRegex(
            ValueError, "No configuration for dataset 1 is feasible"
        ):
            extract_best_from_grid(self.flagged, 1)

    def test_extract_best_under_vmap(self):
        """Under vmap, a dataset without a feasible fit gets an infinite KS distance."""
        best = jax.vmap(lambda i: extract_best_from_grid(self.flagged, i))(
            jnp.arange(3)
        )
        self.assertEqual(best.feasible.tolist(), [True, False, True])
        self.assertEqual(np.isinf(best.ks_dist).tolist(), [False, True, False])

    def test_find_best_config_with_mask(self):
        """With a mask, infeasible fits count as infinitely far."""
        ks = jnp.array([0.1, 0.05, 0.2])
        feasible = jnp.array([True, False, True])
        idx, best_ks = find_best_config(ks, feasible)
        self.assertEqual((int(idx), float(best_ks)), (0, 0.1))
        idx, best_ks = find_best_config(ks)  # without a mask, as before
        self.assertEqual((int(idx), float(best_ks)), (1, 0.05))

    def test_find_best_config_on_a_grid(self):
        """On the issue's grid, the best feasible fit is dataset 0's or 2's 9-term fit."""
        idx, best_ks = find_best_config(self.grid.ks_dist, self.grid.feasible)
        self.assertTrue(bool(self.grid.feasible[tuple(idx)]))
        self.assertAlmostEqual(float(best_ks), float(self.grid.ks_dist[0, 1]))

    def test_find_best_config_raises_when_no_fit_is_feasible(self):
        """No feasible fit at all raises; under jit, best_ks is infinite instead."""
        ks, none = jnp.array([0.1, 0.2]), jnp.array([False, False])
        with self.assertRaisesRegex(
            ValueError, "No configuration in the grid is feasible"
        ):
            find_best_config(ks, none)
        _, best_ks = jax.jit(find_best_config)(ks, none)
        self.assertTrue(bool(jnp.isinf(best_ks)))

    def test_grid_result_without_feasible(self):
        """A GridResult built without feasible selects as before."""
        result = GridResult(metalog=self.grid.metalog, ks_dist=self.grid.ks_dist)
        self.assertIsNone(result.feasible)
        best = extract_best_from_grid(result, 1)
        self.assertIsNone(best.feasible)
        self.assertAlmostEqual(float(best.ks_dist), float(self.grid.ks_dist[1, 1]))


# One bad value per name, as (the index of its level, the value), that no Feasible fit
# can be certified for. An infinite value and one at a bound stay in ascending order, so
# that fit accepts them as quantiles. The bounds are checked_calls.BOUNDS.
BAD_VALUES = {
    MetalogBoundedness.UNBOUNDED: {
        "not a number": (50, np.nan),
        "infinite": (-1, np.inf),
    },
    MetalogBoundedness.STRICTLY_LOWER_BOUND: {
        "not a number": (50, np.nan),
        "infinite": (-1, np.inf),
        "on the bound": (0, 0.0),
        "outside the bound": (0, -1.0),
    },
    MetalogBoundedness.STRICTLY_UPPER_BOUND: {
        "not a number": (50, np.nan),
        "infinite": (0, -np.inf),
        "on the bound": (-1, 0.0),
        "outside the bound": (-1, 1.0),
    },
    MetalogBoundedness.BOUNDED: {
        "not a number": (50, np.nan),
        "infinite": (-1, np.inf),
        "on the lower bound": (0, 0.0),
        "outside the lower bound": (0, -1.0),
        "on the upper bound": (-1, 1.0),
        "outside the upper bound": (-1, 2.0),
    },
}
NUM_DATASETS = 4


@functools.cache
def good_datasets(boundedness):
    """Return NUM_DATASETS datasets whose Feasible fits are all certified."""
    return checked_calls.comparison_data(boundedness, NUM_DATASETS)


def with_bad_value(boundedness, name, position):
    """Return good_datasets with a bad value in the dataset, or slice, at position."""
    level, value = BAD_VALUES[boundedness][name]
    return good_datasets(boundedness).at[position, level].set(value)


class FeasibleGridFlagTest(parameterized.TestCase):
    """Feasible grids follow on_infeasible for a fit they can't certify."""

    TERMS = (5, 9)
    NOT_CERTIFIED = "could not certify its fit as feasible"
    # The solver's limit on its passes, the count of a fit that never converges
    PASS_LIMIT = 60
    BOUNDEDNESS = tuple(
        {"testcase_name": b.name.lower(), "boundedness": b} for b in MetalogBoundedness
    )

    def grid(self, x, boundedness=UNBOUNDED, **options):
        """Fit a Feasible grid of 5 terms, or of the num_terms given."""
        p = params(
            MetalogFitMethod.Feasible,
            5,
            boundedness,
            *checked_calls.BOUNDS[boundedness],
        )
        # Small chunks, because each bad dataset runs its chunk for 60 passes
        return fit_grid(x, DEFAULT_Y, p, chunk_size=NUM_DATASETS, **options)

    def grid_at_pass_limit(self, **options):
        """Fit good datasets with one pass, too few for the 9-term fits of 0 and 3."""
        one_pass = functools.partial(solve_batch, max_iter=1)
        with mock.patch.object(grid_search, "solve_batch", one_pass):
            return self.grid(good_datasets(UNBOUNDED), num_terms=self.TERMS, **options)

    def assert_marked_fits_are_kept(self, result):
        """Check the marked fits' coefficients, KS distances and iteration counts."""
        marked = ~np.asarray(result.feasible)
        # Not all coefficients, because a grid of term counts pads with zeros
        has_nan = np.any(np.isnan(result.metalog.a), axis=-1)
        np.testing.assert_array_equal(has_nan, marked)
        self.assertTrue(np.all(np.isfinite(result.ks_dist)))
        np.testing.assert_array_equal(
            np.asarray(result.iterations)[marked], self.PASS_LIMIT
        )

    @parameterized.named_parameters(*BOUNDEDNESS)
    def test_one_bad_dataset_is_marked(self, boundedness):
        """The bad dataset's fit is marked, and the others are what they were."""
        x = good_datasets(boundedness)
        clean = self.grid(x, boundedness)
        self.assertEqual(clean.feasible.tolist(), [True] * NUM_DATASETS)
        for name in BAD_VALUES[boundedness]:
            for position in range(NUM_DATASETS):
                with self.subTest(value=name, position=position):
                    result = self.grid(
                        with_bad_value(boundedness, name, position), boundedness
                    )
                    others = np.arange(NUM_DATASETS) != position
                    self.assertEqual(result.feasible.tolist(), others.tolist())
                    self.assert_marked_fits_are_kept(result)
                    checked_calls.assert_equivalent(
                        checked_calls.member(clean, others),
                        checked_calls.member(result, others),
                        x[others],
                        DEFAULT_Y,
                    )

    def test_every_grid_shape(self):
        """One dataset, term counts, and datasets with term counts are marked too."""
        x = with_bad_value(UNBOUNDED, "not a number", 1)
        for name, data, terms, expected in (
            ("one dataset", x[1], None, False),
            ("term counts", x[1], self.TERMS, [False, False]),
            (
                "datasets x term counts",
                x,
                self.TERMS,
                [[True, True], [False, False], [True, True], [True, True]],
            ),
        ):
            with self.subTest(grid=name):
                result = self.grid(data, num_terms=terms, on_infeasible="flag")
                self.assertEqual(result.feasible.tolist(), expected)
                self.assert_marked_fits_are_kept(result)

    def test_fit_at_the_pass_limit_is_marked(self):
        """A fit that runs out of passes is marked, and keeps what the solver found."""
        result = self.grid_at_pass_limit()
        self.assertEqual(
            result.feasible.tolist(),
            [[True, False], [True, True], [True, True], [True, False]],
        )
        x = good_datasets(UNBOUNDED)
        design = MetalogBase._get_target(DEFAULT_Y, 9)
        solved = solve_batch(
            get_engine(9), design, x, True, max_iter=1, chunk_size=NUM_DATASETS
        )
        for i in (0, 3):
            with self.subTest(dataset=i):
                a = result.metalog.a[i, 1]
                self.assertFalse(certified(a, 9))
                np.testing.assert_array_equal(a, solved.a_star[i])
                self.assertEqual(int(result.iterations[i, 1]), 1)
                # Rounding can move a KS distance by one multiple of 1/m
                self.assertAlmostEqual(
                    float(result.ks_dist[i, 1]),
                    float(ks_distance(x[i], design @ a)),
                    delta=1.001 / len(DEFAULT_Y),
                )

    def test_selection_skips_marked_fits(self):
        """Dataset 0's best is its 5-term fit, though the marked fit has a lower KS."""
        result = self.grid_at_pass_limit()
        self.assertLess(float(result.ks_dist[0, 1]), float(result.ks_dist[0, 0]))
        best = extract_best_from_grid(result, 0)
        self.assertTrue(bool(best.feasible))
        np.testing.assert_array_equal(best.metalog.a, result.metalog.a[0, 0])
        index, best_ks = find_best_config(result.ks_dist[0], result.feasible[0])
        self.assertEqual((int(index), best_ks), (0, result.ks_dist[0, 0]))

    def test_selection_raises_when_every_fit_is_marked(self):
        """A bad dataset has no best fit, and a grid of bad datasets has none."""
        result = self.grid(
            with_bad_value(UNBOUNDED, "not a number", 1), num_terms=self.TERMS
        )
        with self.assertRaisesRegex(
            ValueError, "No configuration for dataset 1 is feasible"
        ):
            extract_best_from_grid(result, 1)
        index, _ = find_best_config(result.ks_dist, result.feasible)
        self.assertTrue(bool(result.feasible[tuple(index)]))
        result = self.grid(with_bad_value(UNBOUNDED, "not a number", slice(None)))
        self.assertEqual(result.feasible.tolist(), [False] * NUM_DATASETS)
        with self.assertRaisesRegex(
            ValueError, "No configuration in the grid is feasible"
        ):
            find_best_config(result.ks_dist, result.feasible)

    @parameterized.named_parameters(*BOUNDEDNESS)
    def test_raise_for_one_bad_dataset(self, boundedness):
        """Asked to raise, a grid with a bad dataset raises the certification message."""
        for name in BAD_VALUES[boundedness]:
            for position in range(NUM_DATASETS):
                x = with_bad_value(boundedness, name, position)
                with (
                    self.subTest(value=name, position=position),
                    self.assertRaisesRegex(
                        checkify.JaxRuntimeError, self.NOT_CERTIFIED
                    ),
                ):
                    self.grid(x, boundedness, on_infeasible="raise")

    def test_raise_for_every_grid_shape(self):
        """Asked to raise, the other shapes and the pass limit give the same message."""
        x = with_bad_value(UNBOUNDED, "not a number", 1)
        raising = functools.partial(self.grid, on_infeasible="raise")
        for name, run in {
            "one dataset": lambda: raising(x[1]),
            "term counts": lambda: raising(x[1], num_terms=self.TERMS),
            "datasets x term counts": lambda: raising(x, num_terms=self.TERMS),
            "pass limit": lambda: self.grid_at_pass_limit(on_infeasible="raise"),
        }.items():
            with (
                self.subTest(grid=name),
                self.assertRaisesRegex(checkify.JaxRuntimeError, self.NOT_CERTIFIED),
            ):
                run()

    @parameterized.parameters("flag", "raise")
    def test_rank_deficient_levels_raise(self, on_infeasible):
        """Levels that can't determine a fit raise, also next to a bad dataset."""
        two_levels = jnp.where(DEFAULT_Y < 0.5, 0.25, 0.75)
        y = jnp.stack([DEFAULT_Y, DEFAULT_Y, two_levels, DEFAULT_Y])
        p = params(MetalogFitMethod.Feasible, 5)
        for name, x in {
            "good datasets": good_datasets(UNBOUNDED),
            "a bad dataset": with_bad_value(UNBOUNDED, "not a number", 1),
        }.items():
            with (
                self.subTest(data=name),
                self.assertRaisesRegex(
                    checkify.JaxRuntimeError,
                    r"rank deficient.*full_rank = \[ True  True False  True\]",
                ),
            ):
                fit_grid(x, y, p, on_infeasible=on_infeasible)

    @parameterized.named_parameters(*BOUNDEDNESS)
    def test_single_fits_raise(self, boundedness):
        """Without marks, fit and fit_feasible raise, alone and under jax.vmap."""
        p = params(
            MetalogFitMethod.Feasible,
            5,
            boundedness,
            *checked_calls.BOUNDS[boundedness],
        )
        design = MetalogBase._get_target(DEFAULT_Y, 5)

        def fit_one(x):
            return fit(MetalogInputData.from_values(x, DEFAULT_Y, True), p)

        def solve_one(x):
            z = Metalog.quantile_transform(x, boundedness, p.lower_bound, p.upper_bound)
            return fit_feasible(design, z)

        for name in BAD_VALUES[boundedness]:
            x = with_bad_value(boundedness, name, 1)
            not_certified = (checkify.JaxRuntimeError, self.NOT_CERTIFIED)
            alone = vectorized = not_certified
            if name == "not a number":  # fit refuses it as a quantile, before fitting
                alone = (AssertionError, "strictly ascending")
                vectorized = (checkify.JaxRuntimeError, "strictly ascending")
            for call, run, data, expected in (
                ("fit", fit_one, x[1], alone),
                ("vmap of fit", jax.vmap(fit_one), x, vectorized),
                ("fit_feasible", solve_one, x[1], not_certified),
                ("vmap of fit_feasible", jax.vmap(solve_one), x, not_certified),
            ):
                with (
                    self.subTest(value=name, call=call),
                    self.assertRaisesRegex(*expected),
                ):
                    run(data)


if __name__ == "__main__":
    absltest.main()
