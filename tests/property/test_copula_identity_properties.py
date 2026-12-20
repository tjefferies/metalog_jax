# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: the joint model's identities.

Each property holds a fitted joint model to an identity of copula theory,
checked against the model's own other scale, a refit or a definition:

- P-C1: ``logpdf(x)`` is ``copula_logpdf(F(x))`` plus the marginal log
  densities (Sklar 1959);
- P-C2: ``cdf(x)`` is ``copula_cdf(F(x))`` (Sklar 1959);
- P-C3: the marginal cdfs of ``rvs`` are ``copula_rvs`` of the same draw;
- P-C4: C(1, ..., u, ..., 1) = u, on data without ties (Nelsen 2006);
- P-C5: max(sum(u) - d + 1, 0) <= C(u) <= min(u), the Fréchet-Hoeffding
  bounds (Nelsen 2006);
- P-C6: |C(u) - C(v)| <= sum |u - v| (Nelsen 2006);
- P-C7: every box has a non-negative C-volume (Nelsen 2006);
- P-C8: C with one coordinate at 1 is the copula fitted without that column;
- P-C9: reordering the data rows leaves the fit unchanged;
- P-C10: reordering the columns permutes ``logpdf`` and ``cdf``;
- P-C11: negating a column reflects its ranks to n + 1 - R, flips the sign of
  the Student-t correlations with it, and reflects the copula density
  (Nelsen 2006, Theorem 2.4.4);
- P-C12: the Student-t copula density is radially symmetric, c(u) = c(1 - u)
  (Demarta & McNeil 2005);
- P-C13: the empirical beta copula's Spearman identity, 12 int int C - 3 =
  (n - 1) / (n + 1) times the data's Spearman rho, for each pair (Segers,
  Sibuya & Tsukahara 2017);
- P-C14: with ties, each margin's mean is 1/2, C(1, ..., 1) = 1, and the
  Student-t correlation is sin(pi tau_b / 2). Ties make the empirical beta
  margins non-uniform, so uniform margins and the upper Fréchet bound are not
  asserted on tied data.
- P-C15: every marginal of a fitted joint model passes the feasibility
  certificate and isn't one the independent monotonicity check
  (monotonicity.py) decides infeasible, whatever its entry kind: fit settings,
  three-quantile settings or a metalog already fitted (constitution II, III).
  A model that fits keeps Sklar's sample identity on its own draws, and its log
  density is finite at each of them. A rejected marginal makes the fit raise
  the infeasibility error naming the first failing column, and a batch raises
  that dataset's error.

Coverage (FR-047a): every property draws each family it applies to, both term
orders, the three dependence cases, dimensions 2 and 4, and marginals of all
four boundedness types, from ``strategies.copula_mix_datasets()``. P-C8 drops a
column and needs two left, so it runs at dimension 4, where dimension 2's case
is P-C4. P-C14 draws tied data from ``strategies.tied_copula_datasets()`` at
both row counts; the others draw tie-free data at one row count. P-C15 draws its
entries from ``strategies.copula_marginal_entries()``, whose columns draw their
static fields, so its class clears JAX's caches every few examples.

Each marginal but P-C15's is fitted by Feasible (copula_helpers.py describes the
fits and shared settings), so a model compiles once per family, term order and mix.
A failure shrinks to a minimal counterexample; pin it with ``@example`` and, if it's
a real bug, add a regression test in tests/unit/copula.
"""

import itertools

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, event, example, given
from hypothesis import strategies as st
from jax.experimental import checkify
from scipy import stats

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
    _FIXED_METHODS,
    _FIXED_NUM_ROWS,
    _KS_ALPHA,
    _SAMPLE_SEED,
    FEW,
    _BoundedCompileCacheTestCase,
    _fit_dataset,
    _interior_uniforms,
    _rv_params,
    _to_variable_scale,
)
from tests.property.monotonicity import Verdict, monotonicity_verdict

# Joint and copula log densities are held to the contract's absolute 1e-8
# (research R12: 6e-14 measured for Sklar's identity on the log density).
_LOGPDF_ATOL = 1e-8

# The contract's tolerance on a copula CDF: 1e-10 for the empirical beta copula,
# a closed form (4e-15 measured on the axioms), and 1e-4 for the Student-t one,
# whose CDF is a numerical integral within an absolute 1e-4 for 2 <= d <= 20
# (8e-6 measured on the axioms).
_CDF_ATOL = {CopulaFamily.EMPIRICAL_BETA: 1e-10, CopulaFamily.STUDENT_T: 1e-4}

# A uniform from copula_rvs against its sample's marginal cdf: the sample is the
# marginal's quantile at the uniform's logit, so only the round trip's rounding
# separates them (research R12, Sklar identities).
_SAMPLE_ATOL = 1e-10

# Column order changes only the order of sums and products, the Student-t cdf
# included, so logpdf and cdf of reordered columns are held to the catalogue's
# 1e-10 for both families (about 1e-14 measured on the log density, and 0 on
# the Student-t cdf, whose integral orders the variables itself).
_COLUMN_ORDER_ATOL = 1e-10

# Row order changes only the order in which the empirical beta evaluators sum
# over the rows, so their results agree to rounding.
_ROW_ORDER_ATOL = 1e-12

# The Spearman identity is exact for the Gauss-Legendre rule below, so only
# rounding separates its sides (research R12).
_SPEARMAN_ATOL = 1e-10

# Reflection and radial symmetry move a uniform to 1 - u, which rounds, and
# the density is held to the catalogue's 1e-10.
_REFLECTION_ATOL = 1e-10

# C(1, ..., 1) = 1 and the tie-aware correlation, P-C14's exact identities
_TIED_IDENTITY_ATOL = 1e-10

# Each nearby point of the Lipschitz check is moved by at most this much in
# each coordinate, from a fixed seed, so the bound is tested where it is tight
_NEARBY_STEP = 0.02
_NEARBY_SEED = 13

# A margin's sample mean is held to 1/2 within the two-sided normal quantile of
# the suite's significance level, in standard errors of the mean.
_MEAN_STANDARD_ERRORS = stats.norm.isf(_KS_ALPHA / 2)

# Tie-free joint data at one row count, the fixed shapes copula_helpers.py uses;
# the mix of boundedness types is drawn from the short fixed list
_DATASETS = strategies.copula_mix_datasets(num_rows=_FIXED_NUM_ROWS)
_DIM_4_DATASETS = strategies.copula_mix_datasets(
    num_rows=_FIXED_NUM_ROWS, dims=(max(strategies.COPULA_DIMS),)
)
_TIED_DATASETS = strategies.copula_mix_datasets(tied=True)

# Two fixed reorderings of the columns, so a reordered model's mix of marginals
# comes from a short list too: reversal, and a rotation by one
_COLUMN_ORDERS = ("reverse", "rotate")


def _fit(dataset, family):
    """Fit the dataset with a Feasible marginal per column.

    Args:
        dataset: A CopulaDataset.
        family: The CopulaFamily.

    Returns:
        MetalogCopula: The fitted model.
    """
    return _fit_dataset(dataset, _FIXED_METHODS, family)


def _marginal_cdfs(model, points):
    """Each column of the points through its marginal's cdf.

    Args:
        model: A fitted copula.
        points: (m, d) values on the variables' scales.

    Returns:
        np.ndarray: The (m, d) marginal cdfs.
    """
    return np.column_stack(
        [
            np.asarray(marginal.cdf(jnp.asarray(points[:, j])))
            for j, marginal in enumerate(model.marginals)
        ]
    )


def _copula_cdf(model, uniforms):
    """The model's copula cdf at NumPy uniforms, as a NumPy array.

    Args:
        model: A fitted copula.
        uniforms: (..., d) uniforms.

    Returns:
        np.ndarray: The (...) copula cdfs.
    """
    return np.asarray(model.copula_cdf(jnp.asarray(uniforms)))


def _copula_logpdf(model, uniforms):
    """The model's copula log density at NumPy uniforms, as a NumPy array.

    Args:
        model: A fitted copula.
        uniforms: (..., d) uniforms.

    Returns:
        np.ndarray: The (...) copula log densities.
    """
    return np.asarray(model.copula_logpdf(jnp.asarray(uniforms)))


def _box_vertices(lower, upper):
    """Every vertex of each box and the sign of its term in the C-volume.

    Args:
        lower: (m, d) lower corners.
        upper: (m, d) upper corners.

    Returns:
        tuple[np.ndarray, np.ndarray]: The (m, 2**d, d) vertices, and the
            (2**d,) signs, -1 to the power of the number of lower coordinates.
    """
    dim = lower.shape[1]
    choices = np.array(list(itertools.product((False, True), repeat=dim)))
    vertices = np.where(choices[None], upper[:, None], lower[:, None])
    signs = (-1.0) ** np.sum(~choices, axis=1)
    return vertices, signs


def _reordered_columns(dim, name):
    """One of _COLUMN_ORDERS as a list of column positions.

    Args:
        dim: The number of columns d.
        name: "reverse" or "rotate".

    Returns:
        list[int]: The new order of the columns.
    """
    if name == "reverse":
        return list(range(dim))[::-1]
    return [*range(1, dim), 0]


def _reordered_dataset(dataset, columns):
    """The dataset with its columns, settings and IDs in the given order.

    Args:
        dataset: A CopulaDataset.
        columns: The new order of the columns.

    Returns:
        CopulaDataset: The reordered dataset.
    """
    return dataset._replace(
        data=dataset.data[:, columns],
        boundedness=tuple(dataset.boundedness[j] for j in columns),
        lower_bounds=tuple(dataset.lower_bounds[j] for j in columns),
        upper_bounds=tuple(dataset.upper_bounds[j] for j in columns),
        variable_ids=tuple(dataset.variable_ids[j] for j in columns),
        correlation=dataset.correlation[np.ix_(columns, columns)],
    )


def _negated_dataset(dataset, column):
    """The dataset with one column negated, on its mirrored support.

    Args:
        dataset: A CopulaDataset.
        column: The position of the column to negate.

    Returns:
        CopulaDataset: The dataset of -X_column.
    """
    data = dataset.data.copy()
    data[:, column] = -data[:, column]
    boundedness = list(dataset.boundedness)
    lower_bounds = list(dataset.lower_bounds)
    upper_bounds = list(dataset.upper_bounds)
    lower_bounds[column], upper_bounds[column] = strategies.mirror_bounds(
        boundedness[column], lower_bounds[column], upper_bounds[column]
    )
    boundedness[column] = strategies.MIRROR_BOUNDEDNESS[boundedness[column]]
    return dataset._replace(
        data=data,
        boundedness=tuple(boundedness),
        lower_bounds=tuple(lower_bounds),
        upper_bounds=tuple(upper_bounds),
    )


def _gauss_legendre_unit(num_nodes):
    """Gauss-Legendre nodes and weights on [0, 1].

    Args:
        num_nodes: The number of nodes m; the rule is exact for polynomials of
            degree up to 2m - 1.

    Returns:
        tuple[np.ndarray, np.ndarray]: The (m,) nodes and weights.
    """
    nodes, weights = np.polynomial.legendre.leggauss(num_nodes)
    return (nodes + 1) / 2, weights / 2


class SklarIdentityTest(parameterized.TestCase):
    """P-C1 to P-C3: the joint model and its copula agree through the marginals."""

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families())
    def test_logpdf_is_copula_logpdf_plus_marginal_log_densities(self, dataset, family):
        """P-C1: log f(x) = log c(F(x)) + sum_j log f_j(x_j)."""
        model = _fit(dataset, family)
        points = _to_variable_scale(model, _interior_uniforms(model.dim))
        u = _marginal_cdfs(model, points)
        # A metalog's logpdf takes a probability: its density at the value is
        # its density at the value's cdf
        marginal_log_densities = np.column_stack(
            [
                np.asarray(marginal.logpdf(jnp.asarray(u[:, j])))
                for j, marginal in enumerate(model.marginals)
            ]
        )
        expected = _copula_logpdf(model, u) + np.sum(marginal_log_densities, axis=1)
        np.testing.assert_allclose(
            np.asarray(model.logpdf(jnp.asarray(points))),
            expected,
            rtol=0,
            atol=_LOGPDF_ATOL,
        )

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families())
    def test_cdf_is_copula_cdf_of_marginal_cdfs(self, dataset, family):
        """P-C2: F(x) = C(F_1(x_1), ..., F_d(x_d))."""
        model = _fit(dataset, family)
        points = _to_variable_scale(model, _interior_uniforms(model.dim))
        np.testing.assert_allclose(
            np.asarray(model.cdf(jnp.asarray(points))),
            _copula_cdf(model, _marginal_cdfs(model, points)),
            rtol=0,
            atol=_CDF_ATOL[family],
        )

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families())
    def test_marginal_cdfs_of_samples_are_the_copula_samples(self, dataset, family):
        """P-C3: F_j of each joint sample is the copula sample of the same draw."""
        model = _fit(dataset, family)
        rv_params = _rv_params(_SAMPLE_SEED)
        samples = np.asarray(model.rvs(rv_params))
        np.testing.assert_allclose(
            _marginal_cdfs(model, samples),
            np.asarray(model.copula_rvs(rv_params)),
            rtol=0,
            atol=_SAMPLE_ATOL,
        )


class CopulaAxiomTest(parameterized.TestCase):
    """P-C4 to P-C7: the fitted copula is a copula, on data without ties."""

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families())
    def test_copula_has_uniform_margins(self, dataset, family):
        """P-C4: C(1, ..., u, ..., 1) = u for each variable."""
        model = _fit(dataset, family)
        u = _interior_uniforms(model.dim)[:, 0]
        for j in range(model.dim):
            points = np.ones((u.size, model.dim))
            points[:, j] = u
            np.testing.assert_allclose(
                _copula_cdf(model, points),
                u,
                rtol=0,
                atol=_CDF_ATOL[family],
                err_msg=f"variable {j}",
            )

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families())
    def test_copula_lies_within_the_frechet_hoeffding_bounds(self, dataset, family):
        """P-C5: max(sum(u) - d + 1, 0) <= C(u) <= min(u)."""
        model = _fit(dataset, family)
        u = _interior_uniforms(model.dim)
        values = _copula_cdf(model, u)
        lower = np.maximum(np.sum(u, axis=1) - model.dim + 1, 0.0)
        atol = _CDF_ATOL[family]
        np.testing.assert_array_less(lower - atol, values)
        np.testing.assert_array_less(values, np.min(u, axis=1) + atol)

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families())
    def test_copula_is_lipschitz(self, dataset, family):
        """P-C6: |C(u) - C(v)| <= sum |u - v|, for far and for nearby points."""
        model = _fit(dataset, family)
        u = _interior_uniforms(model.dim)
        rng = np.random.default_rng(_NEARBY_SEED)
        nearby = u + rng.uniform(-_NEARBY_STEP, _NEARBY_STEP, size=u.shape)
        values = _copula_cdf(model, u)
        for name, v in (("far", np.roll(u, 1, axis=0)), ("nearby", nearby)):
            gap = np.abs(values - _copula_cdf(model, v))
            bound = np.sum(np.abs(u - v), axis=1) + _CDF_ATOL[family]
            np.testing.assert_array_less(gap, bound, err_msg=name)

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families())
    def test_every_box_has_non_negative_volume(self, dataset, family):
        """P-C7: the C-volume of the box [min(u, v), max(u, v)] is >= 0."""
        model = _fit(dataset, family)
        u = _interior_uniforms(model.dim)
        v = np.roll(u, 1, axis=0)
        vertices, signs = _box_vertices(np.minimum(u, v), np.maximum(u, v))
        volumes = _copula_cdf(model, vertices) @ signs
        np.testing.assert_array_less(-_CDF_ATOL[family], volumes)


class MarginalisingTest(parameterized.TestCase):
    """P-C8: setting a coordinate to 1 drops its column."""

    @FEW
    @given(
        dataset=_DIM_4_DATASETS,
        family=strategies.copula_families(),
        dropped=st.integers(0, max(strategies.COPULA_DIMS) - 1),
    )
    def test_coordinate_at_one_is_the_model_without_that_column(
        self, dataset, family, dropped
    ):
        """P-C8: C(u with u_k = 1) is the copula of the model fitted without k.

        The Student-t submodel keeps the model's degrees of freedom; its
        correlation is the submatrix only when Higham's projection repaired
        neither, so a repaired correlation is not compared.
        """
        model = _fit(dataset, family)
        kept = [j for j in range(model.dim) if j != dropped]
        submodel = strategies.fit_copula_submodel(model, dataset.data, kept)
        if family == CopulaFamily.STUDENT_T:
            assume(not bool(model.projected) and not bool(submodel.projected))
        u = _interior_uniforms(model.dim)
        u[:, dropped] = 1.0
        np.testing.assert_allclose(
            _copula_cdf(model, u),
            _copula_cdf(submodel, u[:, kept]),
            rtol=0,
            atol=_CDF_ATOL[family],
        )


class PermutationTest(parameterized.TestCase):
    """P-C9 and P-C10: the order of rows and of columns."""

    @FEW
    @given(
        dataset=_DATASETS,
        family=strategies.copula_families(),
        seed=st.integers(0, 2**32 - 1),
    )
    def test_reordering_rows_leaves_the_fit_unchanged(self, dataset, family, seed):
        """P-C9: shuffled rows give the same marginals and the same copula.

        Each marginal is fitted from its column's sorted values, so its
        coefficients are identical. The Student-t correlation comes from pair
        counts and nu from an argmax, so the whole Student-t model is identical;
        the empirical beta ranks move with their rows, so its evaluators sum in
        another order and agree to rounding.
        """
        model = _fit(dataset, family)
        rows = np.random.default_rng(seed).permutation(dataset.data.shape[0])
        shuffled = _fit(dataset._replace(data=dataset.data[rows]), family)
        for j, (actual, expected) in enumerate(
            zip(shuffled.marginals, model.marginals, strict=True)
        ):
            np.testing.assert_array_equal(
                np.asarray(actual.a), np.asarray(expected.a), err_msg=f"marginal {j}"
            )
        u = _interior_uniforms(model.dim)
        points = jnp.asarray(_to_variable_scale(model, u))
        outputs = {
            "copula_cdf": lambda m: _copula_cdf(m, u),
            "copula_logpdf": lambda m: _copula_logpdf(m, u),
            "cdf": lambda m: np.asarray(m.cdf(points)),
            "logpdf": lambda m: np.asarray(m.logpdf(points)),
        }
        if family == CopulaFamily.STUDENT_T:
            for name in ("correlation", "df", "projected"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(shuffled, name)),
                    np.asarray(getattr(model, name)),
                    err_msg=name,
                )
            for name, output in outputs.items():
                np.testing.assert_array_equal(
                    output(shuffled), output(model), err_msg=name
                )
            return
        num_rows = int(model.num_rows)
        np.testing.assert_array_equal(
            np.asarray(shuffled.ranks)[:num_rows],
            np.asarray(model.ranks)[:num_rows][rows],
        )
        for name, output in outputs.items():
            np.testing.assert_allclose(
                output(shuffled),
                output(model),
                rtol=0,
                atol=_ROW_ORDER_ATOL,
                err_msg=name,
            )

    @FEW
    @given(
        dataset=_DATASETS,
        family=strategies.copula_families(),
        order=st.sampled_from(_COLUMN_ORDERS),
    )
    def test_reordering_columns_permutes_logpdf_and_cdf(self, dataset, family, order):
        """P-C10: the model of reordered columns at reordered points is the same."""
        model = _fit(dataset, family)
        columns = _reordered_columns(model.dim, order)
        reordered = _fit(_reordered_dataset(dataset, columns), family)
        points = _to_variable_scale(model, _interior_uniforms(model.dim))
        moved = jnp.asarray(points[:, columns])
        points = jnp.asarray(points)
        for name in ("logpdf", "cdf"):
            np.testing.assert_allclose(
                np.asarray(getattr(reordered, name)(moved)),
                np.asarray(getattr(model, name)(points)),
                rtol=0,
                atol=_COLUMN_ORDER_ATOL,
                err_msg=name,
            )


class ReflectionTest(parameterized.TestCase):
    """P-C11 and P-C12: reflecting a column, and radial symmetry."""

    @FEW
    @given(
        dataset=_DATASETS,
        family=strategies.copula_families(),
        column=st.integers(0, max(strategies.COPULA_DIMS) - 1),
    )
    def test_negating_a_column_reflects_the_copula(self, dataset, family, column):
        """P-C11: ranks n + 1 - R, Student-t signs flipped, density reflected.

        The model of -X_k is fitted on the mirrored support of X_k's
        boundedness type. Its copula density at u with u_k replaced by
        1 - u_k is the model's density at u.
        """
        model = _fit(dataset, family)
        column %= model.dim
        negated = _fit(_negated_dataset(dataset, column), family)
        if family == CopulaFamily.EMPIRICAL_BETA:
            num_rows = int(model.num_rows)
            expected = np.asarray(model.ranks)[:num_rows].copy()
            expected[:, column] = num_rows + 1 - expected[:, column]
            np.testing.assert_array_equal(
                np.asarray(negated.ranks)[:num_rows], expected
            )
        elif bool(model.projected) or bool(negated.projected):
            event("Higham's projection repaired a correlation")
        else:
            signs = np.ones(model.dim)
            signs[column] = -1.0
            np.testing.assert_array_equal(
                np.asarray(negated.correlation),
                np.outer(signs, signs) * np.asarray(model.correlation),
            )
            self.assertEqual(float(negated.df), float(model.df))
        u = _interior_uniforms(model.dim)
        reflected = u.copy()
        reflected[:, column] = 1 - reflected[:, column]
        np.testing.assert_allclose(
            _copula_logpdf(negated, reflected),
            _copula_logpdf(model, u),
            rtol=0,
            atol=_REFLECTION_ATOL,
        )

    @FEW
    @given(dataset=_DATASETS)
    def test_student_t_copula_density_is_radially_symmetric(self, dataset):
        """P-C12: the Student-t copula has c(u) = c(1 - u)."""
        model = _fit(dataset, CopulaFamily.STUDENT_T)
        u = _interior_uniforms(model.dim)
        np.testing.assert_allclose(
            _copula_logpdf(model, 1 - u),
            _copula_logpdf(model, u),
            rtol=0,
            atol=_REFLECTION_ATOL,
        )


class SpearmanIdentityTest(parameterized.TestCase):
    """P-C13: the empirical beta copula keeps the data's Spearman rho."""

    @FEW
    @given(dataset=_DATASETS)
    def test_empirical_beta_spearman_rho_is_the_scaled_data_rho(self, dataset):
        """P-C13: 12 int int C(u_i, u_j) du_i du_j - 3 = (n - 1)/(n + 1) rho_ij.

        Without ties, each margin of the pair is a mean of Beta(r, n + 1 - r)
        cdfs, polynomials of degree n, so a Gauss-Legendre rule of n // 2 + 1
        nodes on each axis integrates C exactly.
        """
        model = _fit(dataset, CopulaFamily.EMPIRICAL_BETA)
        num_rows = dataset.data.shape[0]
        nodes, weights = _gauss_legendre_unit(num_rows // 2 + 1)
        first, second = (grid.ravel() for grid in np.meshgrid(nodes, nodes))
        pair_weights = np.outer(weights, weights).ravel()
        pairs = list(itertools.combinations(range(model.dim), 2))
        points = np.ones((len(pairs), first.size, model.dim))
        for p, (i, j) in enumerate(pairs):
            points[p, :, i] = first
            points[p, :, j] = second
        integrals = _copula_cdf(model, points) @ pair_weights
        rho = np.array(
            [
                stats.spearmanr(dataset.data[:, i], dataset.data[:, j]).statistic
                for i, j in pairs
            ]
        )
        np.testing.assert_allclose(
            12 * integrals - 3,
            (num_rows - 1) / (num_rows + 1) * rho,
            rtol=0,
            atol=_SPEARMAN_ATOL,
        )


class TiedDataTest(parameterized.TestCase):
    """P-C14: the properties that still hold with ties."""

    @FEW
    @given(dataset=_TIED_DATASETS, family=strategies.copula_families())
    def test_tied_data_keep_mean_mass_and_rank_correlation(self, dataset, family):
        """P-C14: margin means 1/2, C(1, ..., 1) = 1, rho = sin(pi tau_b / 2).

        Average ranks sum to n(n + 1)/2 in each column, so each empirical beta
        margin, a mean of Beta(R, n + 1 - R) laws, has mean 1/2 with ties too;
        a Student-t margin is uniform. The means are those of the copula
        samples, held to sampling error.
        """
        model = _fit(dataset, family)
        ones = np.ones((1, model.dim))
        np.testing.assert_allclose(
            _copula_cdf(model, ones), 1.0, rtol=0, atol=_TIED_IDENTITY_ATOL
        )
        samples = np.asarray(model.copula_rvs(_rv_params(_SAMPLE_SEED)))
        standard_errors = np.std(samples, axis=0, ddof=1) / np.sqrt(len(samples))
        np.testing.assert_array_less(
            np.abs(np.mean(samples, axis=0) - 0.5),
            _MEAN_STANDARD_ERRORS * standard_errors,
        )
        if family != CopulaFamily.STUDENT_T:
            return
        if bool(model.projected):
            event("Higham's projection repaired the correlation")
            return
        rows, columns = np.triu_indices(model.dim, k=1)
        tau_b = [
            stats.kendalltau(dataset.data[:, i], dataset.data[:, j]).statistic
            for i, j in zip(rows, columns, strict=True)
        ]
        np.testing.assert_allclose(
            np.asarray(model.correlation)[rows, columns],
            np.sin(np.pi / 2 * np.asarray(tau_b)),
            rtol=0,
            atol=_TIED_IDENTITY_ATOL,
        )


# The marginal cdf of a joint draw equals the copula draw it came from to
# 1e-10: the quantile and the cdf invert each other to rounding (spec FR-020;
# research.md, R12)
SKLAR_SAMPLE_ATOL = 1e-10
# P-C15's datasets in the batch that holds a rejected marginal
_BATCH_SIZE = 2

# P-C15's pinned counterexample: column 0 holds the Student-t sample of property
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
