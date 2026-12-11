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
    None exported yet.

Functions:
    None exported yet.

Example:
    >>> import metalog_jax.copula
    >>> metalog_jax.copula.__all__
    []

See Also:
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

__all__: list[str] = []
