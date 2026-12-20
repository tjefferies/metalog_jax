# Copyright: Travis Jefferies 2026
"""Regression tests: a NaN coordinate makes a joint result NaN (FR-040).

Before the rule of FR-040, the empirical beta joint cumulative probability
at a point with a NaN coordinate and another coordinate at or below its
variable's lower end was 0: the shared ``_cdf_from_logits`` set the result to
0 wherever a logit was -inf and never looked for NaN. The Student-t family's
own path already returned NaN (spec.md, Edge Cases).

Now a NaN coordinate makes the joint cumulative probability NaN for both
families, on the variables' scale (``cdf``) and on the copula scale
(``copula_cdf``), even where another coordinate alone would make it 0. The log
density and density were NaN there already, and stay so.

Each family fits one four-variable model, a column of each boundedness type.
"""

import functools

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.copula.enums import CopulaFamily
from metalog_jax.copula.fit import fit_copula
from tests.property import strategies

_SEED = 20261220
_NUM_ROWS = 300
_NUM_TERMS = 7
_DEPENDENCE = 0.8
_DF = 5.0
_BOUNDEDNESS = strategies.BOUNDEDNESS

# Points on the variables' scale: column 0 is NaN, and another coordinate is
# -inf, or below the lower bound 0 of the lower-bounded column (column
# _LOWER_BOUNDED), each of which alone makes the cumulative probability 0.
_LOWER_BOUNDED = _BOUNDEDNESS.index(MetalogBoundedness.STRICTLY_LOWER_BOUND)
_BELOW_LOWER_BOUND = -1.0
# Points on the copula scale: column 0 is NaN, and another uniform is 0 or
# below 0.
_LOW_UNIFORMS = (0.0, -0.5)


@functools.cache
def _model(family):
    """The family's model of the Gaussian copula data, fitted once.

    Args:
        family: The CopulaFamily; a Student-t model has fixed df = 5.

    Returns:
        MetalogCopula: The fitted model.
    """
    dim = len(_BOUNDEDNESS)
    rng = np.random.default_rng(_SEED)
    correlation = strategies.dependence_correlation(dim, _DEPENDENCE)
    z = rng.multivariate_normal(np.zeros(dim), correlation, size=_NUM_ROWS)
    data = np.column_stack(
        [strategies.to_support(z[:, j], b) for j, b in enumerate(_BOUNDEDNESS)]
    )
    entries = [
        MetalogParameters(
            boundedness=boundedness,
            method=MetalogFitMethod.Feasible,
            lower_bound=strategies.SUPPORT_BOUNDS[boundedness][0],
            upper_bound=strategies.SUPPORT_BOUNDS[boundedness][1],
            num_terms=_NUM_TERMS,
        )
        for boundedness in _BOUNDEDNESS
    ]
    df = _DF if family == CopulaFamily.STUDENT_T else None
    return fit_copula(
        jnp.asarray(data), entries, list(range(dim)), family=family, df=df
    )


def _median_point(model):
    """Each marginal's median, a point inside every support."""
    return np.array([float(m.ppf(jnp.asarray(0.5))) for m in model.marginals])


def _value_points(model):
    """Points with column 0 NaN and one coordinate that alone gives cdf 0.

    Args:
        model: The fitted model.

    Returns:
        np.ndarray: (2 (d - 1) + 1, d) points: -inf in each other column, the
        lower-bounded column below its bound, all with column 0 NaN.
    """
    median = _median_point(model)
    points = []
    for column in range(1, len(median)):
        point = median.copy()
        point[column] = -np.inf
        points.append(point)
    point = median.copy()
    point[_LOWER_BOUNDED] = _BELOW_LOWER_BOUND
    points.append(point)
    points = np.array(points)
    points[:, 0] = np.nan
    return points


def _uniform_points(dim):
    """Copula-scale points with column 0 NaN and another uniform at or below 0.

    Args:
        dim: The number of variables d.

    Returns:
        np.ndarray: (len(_LOW_UNIFORMS) (d - 1), d) points.
    """
    points = []
    for low in _LOW_UNIFORMS:
        for column in range(1, dim):
            point = np.full(dim, 0.5)
            point[column] = low
            points.append(point)
    points = np.array(points)
    points[:, 0] = np.nan
    return points


def _family_cases():
    """Named parameters, one per family."""
    return [
        {"testcase_name": f"_{family.name}", "family": family}
        for family in CopulaFamily
    ]


class JointNanCoordinateTest(parameterized.TestCase):
    """A NaN coordinate makes a joint model's results NaN in both families."""

    @parameterized.named_parameters(_family_cases())
    def test_cdf_with_nan_and_a_coordinate_below_the_support_is_nan(self, family):
        """The defect's case: (NaN, -inf) gave 0 for the empirical beta model."""
        model = _model(family)
        points = jnp.asarray(_value_points(model))
        np.testing.assert_array_equal(
            np.asarray(model.cdf(points)), np.full(points.shape[0], np.nan)
        )

    @parameterized.named_parameters(_family_cases())
    def test_copula_cdf_with_nan_and_a_uniform_at_or_below_zero_is_nan(self, family):
        """On the copula scale, (NaN, 0) and (NaN, -0.5) are NaN too."""
        model = _model(family)
        points = jnp.asarray(_uniform_points(model.dim))
        np.testing.assert_array_equal(
            np.asarray(model.copula_cdf(points)), np.full(points.shape[0], np.nan)
        )

    @parameterized.named_parameters(_family_cases())
    def test_densities_with_nan_and_a_coordinate_below_the_support_are_nan(
        self, family
    ):
        """The log density and density are NaN at the same points."""
        model = _model(family)
        points = jnp.asarray(_value_points(model))
        uniforms = jnp.asarray(_uniform_points(model.dim))
        for name, values in (
            ("logpdf", model.logpdf(points)),
            ("pdf", model.pdf(points)),
            ("copula_logpdf", model.copula_logpdf(uniforms)),
            ("copula_pdf", model.copula_pdf(uniforms)),
        ):
            with self.subTest(name):
                self.assertTrue(np.isnan(np.asarray(values)).all())

    @parameterized.named_parameters(_family_cases())
    def test_cdf_without_nan_is_zero_below_the_support(self, family):
        """Without the NaN, a coordinate at -inf still gives cdf 0."""
        model = _model(family)
        points = _value_points(model)
        points[:, 0] = _median_point(model)[0]
        np.testing.assert_array_equal(
            np.asarray(model.cdf(jnp.asarray(points))), np.zeros(points.shape[0])
        )


if __name__ == "__main__":
    absltest.main()
