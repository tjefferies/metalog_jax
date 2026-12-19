# Copyright: Travis Jefferies 2026
"""Copulas with metalog marginals.

Sklar's theorem (Sklar 1959) splits any continuous joint distribution of
``X_1, ..., X_d`` into its marginal distributions ``F_1, ..., F_d`` and a copula
``C``, a joint distribution on the unit cube with uniform margins:

    ``F(x_1, ..., x_d) = C(F_1(x_1), ..., F_d(x_d))``

This package pairs metalog marginals, one per variable, with a copula that
carries the dependence between them. It offers two copula families:

* The empirical beta copula (Segers, Sibuya & Tsukahara 2017): non-parametric,
  a smooth version of the empirical copula built from the data's average ranks.
* The Student-t copula (Demarta & McNeil 2005): parametric, with a correlation
  matrix estimated from Kendall's tau-b and degrees of freedom either fixed or
  chosen by profile likelihood.

The package is not imported by ``import metalog_jax``; import
``metalog_jax.copula`` explicitly.

Classes:
    MetalogCopula: Base class of the fitted copula models, with loads and load.
    EmpiricalBetaMetalogCopula: Metalog marginals with an empirical beta copula.
    StudentTMetalogCopula: Metalog marginals with a Student-t copula.
    ConditionalMetalogCopula: Base class of the conditioned scenarios of a model.
    EmpiricalBetaConditionalMetalogCopula: A conditioned empirical beta model.
    StudentTConditionalMetalogCopula: A conditioned Student-t model.
    CopulaFamily: Copula families (EMPIRICAL_BETA, STUDENT_T).
    DependenceEstimator: Dependence estimators (EMPIRICAL_RANKS, KENDALL_TAU_B).
    DegreesOfFreedomMethod: Student-t degrees of freedom (FIXED, PROFILE_LIKELIHOOD).
    ConditionMode: How a variable is conditioned (FREE, EQUAL, INTERVAL).
    CopulaPlotOptions: Plot types (PDF, CDF, SF, SAMPLES, DEPENDENCE).
    CopulaPlotScale: Plot scales (DATA, COPULA).

Functions:
    fit_copula: Fit metalog marginals and a copula to a sample or a batch of samples.

Example:
    >>> import numpy as np
    >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
    >>> from metalog_jax.base import MetalogParameters
    >>> from metalog_jax.copula import CopulaFamily, MetalogCopula, fit_copula
    >>> data = np.random.default_rng(0).standard_normal((200, 2))
    >>> params = MetalogParameters(
    ...     boundedness=MetalogBoundedness.UNBOUNDED,
    ...     method=MetalogFitMethod.Feasible,
    ...     lower_bound=0.0, upper_bound=0.0, num_terms=3
    ... )
    >>> model = fit_copula(data, params, [0, 1], family=CopulaFamily.STUDENT_T)
    >>> isinstance(model, MetalogCopula), model.family.name, model.dim
    (True, 'STUDENT_T', 2)

See Also:
    metalog_jax.copula.fit: fit_copula and the marginal entries it accepts.
    metalog_jax.copula.base: The model and conditioned-scenario base classes.
    metalog_jax.copula.empirical_beta: The empirical beta family.
    metalog_jax.copula.student_t: The Student-t family.
    metalog_jax.copula.enums: The public enums.
    metalog_jax.metalog: Fitting the univariate metalog marginals.
    metalog_jax.base.core: The marginal distribution classes.

References:
    Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
    Publications de l'Institut de Statistique de l'Université de Paris, 8,
    229-231.
    Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta copula.
    Journal of Multivariate Analysis, 155, 35-51.
    https://doi.org/10.1016/j.jmva.2016.11.010
    Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
    International Statistical Review, 73(1), 111-129.
    https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
"""

from metalog_jax.copula.base import ConditionalMetalogCopula, MetalogCopula
from metalog_jax.copula.empirical_beta import (
    EmpiricalBetaConditionalMetalogCopula,
    EmpiricalBetaMetalogCopula,
)
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
    DegreesOfFreedomMethod,
    DependenceEstimator,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.copula.student_t import (
    StudentTConditionalMetalogCopula,
    StudentTMetalogCopula,
)

__all__ = [
    "ConditionMode",
    "ConditionalMetalogCopula",
    "CopulaFamily",
    "CopulaPlotOptions",
    "CopulaPlotScale",
    "DegreesOfFreedomMethod",
    "DependenceEstimator",
    "EmpiricalBetaConditionalMetalogCopula",
    "EmpiricalBetaMetalogCopula",
    "MetalogCopula",
    "StudentTConditionalMetalogCopula",
    "StudentTMetalogCopula",
    "fit_copula",
]
