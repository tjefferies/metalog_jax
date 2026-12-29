Getting Started
===============

This guide will help you get started with metalog-jax.

Installation
------------

Install metalog-jax using pip:

.. code-block:: bash

   pip install metalog-jax

Or with uv:

.. code-block:: bash

   uv pip install metalog-jax

Basic Usage
-----------

Fitting a Metalog Distribution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The simplest way to use metalog-jax is to fit a distribution to your data using
the ``fit`` function from ``metalog_jax.metalog``:

.. code-block:: python

   import jax.numpy as jnp
   from metalog_jax.base import MetalogInputData, MetalogParameters
   from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
   from metalog_jax.metalog import fit

   # Create validated input data using from_values()
   raw_data = jnp.array([1.2, 2.3, 2.8, 3.5, 4.1, 5.6])
   data = MetalogInputData.from_values(
       x=raw_data,
       y=jnp.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.95]),
       precomputed_quantiles=False  # Raw samples, not precomputed quantiles
   )

   # Configure metalog parameters (with Feasible, fit returns a valid distribution
   # or raises)
   metalog_params = MetalogParameters(
       boundedness=MetalogBoundedness.UNBOUNDED,
       method=MetalogFitMethod.Feasible,
       lower_bound=0.0,
       upper_bound=0.0,
       num_terms=5
   )

   # Fit the metalog distribution
   m = fit(data, metalog_params)

   # Evaluate the quantile function (inverse CDF)
   q_75 = m.ppf(jnp.array([0.75]))

   # Compute distribution properties
   mean_val = m.mean
   median_val = m.median
   variance_val = m.var
   std_val = m.std

Printing the model shows its fitted quantile function, with each coefficient on
its basis function (Keelin 2016, Definition 1). ``print(m)`` writes one line with 6
significant digits, ``repr(m)`` the same line at full precision, and ``m.print()``
one term per line. An unbounded metalog's Q(y) is the sum of its terms:

.. code-block:: pycon

   >>> print(m)
   Metalog(5 terms, Feasible, unbounded): Q(y) = 3.12062 + 0.648856 ln(y/(1-y)) - 0.489575 (y - 0.5) ln(y/(1-y)) + 0.260971 (y - 0.5) + 3.67023 (y - 0.5)^2
   >>> m.print()
   Metalog: 5 terms, Feasible, unbounded
     Q(y) = 3.12062
            + 0.648856 ln(y/(1-y))
            - 0.489575 (y - 0.5) ln(y/(1-y))
            + 0.260971 (y - 0.5)
            + 3.67023 (y - 0.5)^2

In Jupyter, a bare ``m`` renders the equation as typeset math.

SPT Metalog (3-Term Closed-Form)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a simpler 3-term metalog with closed-form solutions, use the SPT (Symmetric
Percentile Triplet) variant. SPT uses exactly three quantiles: alpha, 0.5 (median),
and (1 - alpha):

.. code-block:: python

   import jax.numpy as jnp
   from metalog_jax.base import MetalogBoundedness, SPTMetalogParameters
   from metalog_jax.metalog import fit_spt_metalog

   # Generate sample data
   data = jnp.array([1.2, 2.3, 2.8, 3.5, 4.1, 5.6, 6.2, 7.8, 9.1])

   # Configure SPT parameters (uses 10th, 50th, 90th percentiles with alpha=0.1)
   params = SPTMetalogParameters(
       boundedness=MetalogBoundedness.UNBOUNDED,
       alpha=0.1,
       lower_bound=0.0,
       upper_bound=0.0,
   )

   spt = fit_spt_metalog(data, params)

   # Evaluate quantile function
   q_25 = spt.ppf(jnp.array([0.25]))

   # Compute properties
   mean_val = spt.mean
   std_val = spt.std

If you already have the three quantiles, for example an expert's 10th, 50th and
90th percentile assessments, pass them with ``precomputed_quantiles=True``. Without
it, three values are treated as data and interpolated, so the fit wouldn't pass
through them:

.. code-block:: python

   assessed = jnp.array([2.0, 4.0, 7.0])  # 10th, 50th and 90th percentiles
   spt = fit_spt_metalog(assessed, params, precomputed_quantiles=True)

   # Fit many assessments at once
   import jax

   batch = jnp.array([[2.0, 4.0, 7.0], [1.0, 1.5, 3.0]])
   coefficients = jax.vmap(
       lambda q: fit_spt_metalog(q, params, precomputed_quantiles=True).a
   )(batch)

Using Pre-computed Quantiles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you already have quantile values (e.g., from expert elicitation), use
``precomputed_quantiles=True``:

.. code-block:: python

   import jax.numpy as jnp
   from metalog_jax.base import MetalogInputData, MetalogParameters
   from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
   from metalog_jax.metalog import fit

   # Pre-computed quantiles (must be strictly ascending)
   quantiles = jnp.array([5.0, 10.0, 20.0])
   probability_levels = jnp.array([0.1, 0.5, 0.9])

   # Create input data with precomputed quantiles
   data = MetalogInputData.from_values(
       x=quantiles,
       y=probability_levels,
       precomputed_quantiles=True
   )

   params = MetalogParameters(
       boundedness=MetalogBoundedness.UNBOUNDED,
       method=MetalogFitMethod.Feasible,
       lower_bound=0.0,
       upper_bound=0.0,
       num_terms=3
   )

   m = fit(data, params)

.. note::

   With symmetric probabilities (for example the 1st, 10th, 25th, 50th, 75th, 90th
   and 99th percentiles) and exactly as many terms as quantiles, the default Metalog
   2.0 term order (below) always has a unique fit. The 2016 order
   (``term_order=TermOrder.KEELIN_2016``) has none for 7, 11, 15, ... terms
   (Baucells, Chrisman, Keelin and Xu 2025, Proposition 2), so ``fit`` raises there
   for OLS and Feasible.

Metalog 2.0 Term Order
~~~~~~~~~~~~~~~~~~~~~~

metalog-jax writes a metalog's terms in the Metalog 2.0 order of Baucells,
Chrisman, Keelin and Xu (2025): 1, L, xL, x, x², x²L, x³L, x³, x⁴, ..., with
x = y - 0.5 and L = ln(y/(1-y)). Earlier releases used Keelin's (2016) order, which
differs from the 7th term on: 1, L, xL, x, x², x²L, x³, x³L, ... Set
``term_order=TermOrder.KEELIN_2016`` to use it, for example to reproduce earlier
results or Keelin's published tables. For 7, 11, 15, ... terms, the default fits
as many symmetric percentiles as terms, where the 2016 order can't:

.. code-block:: python

   # An expert's 5th, 10th, 25th, 50th, 75th, 90th and 95th percentiles
   probabilities = jnp.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
   percentiles = jnp.array([1.0, 1.6, 2.4, 3.2, 4.3, 6.0, 7.5])
   data = MetalogInputData.from_values(
       percentiles, probabilities, precomputed_quantiles=True
   )

   params = MetalogParameters(
       boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
       method=MetalogFitMethod.Feasible,
       lower_bound=0.0,
       upper_bound=0.0,
       num_terms=7,  # with term_order=TermOrder.KEELIN_2016, fit raises here
   )
   m = fit(data, params)
   m.print()  # the 7th term is (y - 0.5)^3 ln(y/(1-y))

Every fit method, the distribution methods, ``fit_grid``, ``print`` and ``save``
read the coefficients in the model's order, and the tools in
``metalog_jax.feasibility`` default to the same order (``DEFAULT_TERM_ORDER``).
``save`` writes ``term_order``, except for the 2016 order; JSON without it, including
every file saved by an earlier release, loads in the 2016 order. For any term count
outside 7, 11, 15, ..., the two orders hold the same terms in a different order:
``m.with_term_order(TermOrder.KEELIN_2016)`` rewrites a model in the other order
without changing its distribution, and ``convert_term_order(a, source, target)`` does
the same for a coefficient vector. With 7 or more terms, a model built from
coefficients in the 2016 order, such as plain arrays saved by an earlier release,
needs ``term_order=TermOrder.KEELIN_2016``.

Bounded Distributions
---------------------

For data with known bounds, use bounded metalog variants:

.. code-block:: python

   from metalog_jax.base import MetalogInputData, MetalogParameters
   from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
   from metalog_jax.metalog import fit

   # Bounded metalog for data in [0, 100]
   params = MetalogParameters(
       boundedness=MetalogBoundedness.BOUNDED,
       method=MetalogFitMethod.Feasible,
       num_terms=5,
       lower_bound=0.0,
       upper_bound=100.0,
   )

   m = fit(data, params)

A bounded or semi-bounded metalog maps M(y) back to its support, and ``m.print()``
shows how. ``verbose=True`` substitutes M(y)'s terms into Q(y), which uses M(y)
twice when bounded on both sides:

.. code-block:: pycon

   >>> m.print()
   Metalog: 5 terms, Feasible, bounded on (0, 100)
     Q(y) = (0 + 100 exp(M(y))) / (1 + exp(M(y)))
     M(y) = -3.43207
            + 0.257519 ln(y/(1-y))
            - 0.355297 (y - 0.5) ln(y/(1-y))
            - 0.110991 (y - 0.5)
            + 1.48334 (y - 0.5)^2
   >>> m.print(m=False, verbose=True)
   Metalog: 5 terms, Feasible, bounded on (0, 100)
     Q(y) = (0 + 100 exp(-3.43207 + 0.257519 ln(y/(1-y)) - 0.355297 (y - 0.5) ln(y/(1-y)) - 0.110991 (y - 0.5) + 1.48334 (y - 0.5)^2))
            / (1 + exp(-3.43207 + 0.257519 ln(y/(1-y)) - 0.355297 (y - 0.5) ln(y/(1-y)) - 0.110991 (y - 0.5) + 1.48334 (y - 0.5)^2))

Boundedness options, with the quantile function each one prints:

- ``MetalogBoundedness.UNBOUNDED``: Full real line support (-∞, ∞); Q(y) = M(y)
- ``MetalogBoundedness.STRICTLY_LOWER_BOUND``: Support on (lower_bound, ∞);
  Q(y) = L + exp(M(y))
- ``MetalogBoundedness.STRICTLY_UPPER_BOUND``: Support on (-∞, upper_bound);
  Q(y) = U - exp(-M(y))
- ``MetalogBoundedness.BOUNDED``: Support on (lower_bound, upper_bound);
  Q(y) = (L + U exp(M(y))) / (1 + exp(M(y)))

``MetalogParameters`` raises a ``ValueError`` for a bound the type uses that's
infinite or NaN, for a ``BOUNDED`` ``lower_bound`` that isn't below
``upper_bound``, and for ``num_terms`` outside 2 to 30. A metalog has from 2 to
30 terms wherever one is made, so fitting, every grid search and loading a saved
file refuse other counts too. A type ignores the bounds it doesn't use.

Fit Methods
-----------

Set ``MetalogParameters.method`` to choose how the coefficients are fitted. Start
with ``MetalogFitMethod.Feasible``:

- **Feasible** (``metalog_jax.feasibility``, recommended): The best least-squares fit
  among valid metalogs (Baucells et al. 2025). ``fit`` returns a valid
  distribution or raises, and ``fit_grid`` marks a fit the solver can't certify
- **OLS** (``metalog_jax.regression.ols``): Closed-form least squares with no
  regularization; the fastest method in a large grid, where ``fit_grid`` marks its
  invalid fits
- **LASSO** (``metalog_jax.regression.lasso``): L1 regularization for sparse solutions

Always-Feasible Fitting
~~~~~~~~~~~~~~~~~~~~~~~

``MetalogFitMethod.Feasible`` is the recommended fit method. It returns the best
least-squares fit among valid metalogs: the coefficient vector a* from Baucells,
Chrisman, Keelin and Xu (2025), `On the Properties of the Metalog Distribution
<https://doi.org/10.2139/ssrn.5279416>`_. It works with every boundedness option.

It works in either term order: the paper's Metalog 2.0 order, the default, or
Keelin's (2016) (see `Metalog 2.0 Term Order`_). For bounded and semi-bounded metalogs the
fit, like OLS, is least squares on the log- or logit-transformed quantiles (the
paper's Section 4.10); the back-transform keeps it valid.

Plain least squares (OLS) and Lasso can return coefficients whose density goes
negative somewhere, which makes the fit an invalid distribution, and this is more
likely as you add terms. ``fit`` refuses such a fit: every result, whatever the
method, must pass the exact feasibility certificate, ``check_feasibility``, or
``fit`` raises (see `Certified Fits`_). With ``Feasible``, ``fit`` returns a valid
distribution, or raises if the solver can't certify its fit.

.. code-block:: python

   from metalog_jax.base import MetalogInputData, MetalogParameters
   from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
   from metalog_jax.metalog import fit

   metalog_params = MetalogParameters(
       boundedness=MetalogBoundedness.UNBOUNDED,
       method=MetalogFitMethod.Feasible,
       lower_bound=0.0,
       upper_bound=0.0,
       num_terms=9
   )

   m = fit(data, metalog_params)  # density is non-negative everywhere

When the OLS fit is already valid, ``Feasible`` returns exactly the OLS
coefficients, so choosing it costs nothing in fit quality. It takes no
``regression_hyperparams``; passing them raises a ``TypeError``.

``metalog_jax.feasibility`` also exposes the underlying tools, all ``jit`` and
``vmap`` compatible:

.. code-block:: python

   from metalog_jax.feasibility import best_feasible_fit, check_feasibility, get_engine

   res = best_feasible_fit(x, y, num_terms=6)             # a*, RSS, iterations, certificate
   report = check_feasibility(get_engine(6), res.a_star)  # exact: every mode and both tails

``check_feasibility`` is exact rather than grid-based, so it cannot miss a region of
negative density, including one in the far tails beyond the probabilities of
``DEFAULT_Y``. Every sign it tests is decided exactly up to floating-point rounding,
whatever the scale of the coefficients.

Certified Fits
~~~~~~~~~~~~~~

Every metalog that ``fit`` returns is *certified*: it has passed the feasibility
certificate, the exact check above that its quantile function doesn't decrease
anywhere in (0, 1), both tails included. This holds for all three fit methods and
for ``fit_spt_metalog``. A least-squares or Lasso fit that fails the certificate
isn't returned: ``fit`` raises ``checkify.JaxRuntimeError`` with a message that says
the model failed the feasibility certificate and names ``MetalogFitMethod.Feasible``
as the remedy. Fit the same data with ``Feasible``, or with fewer terms:

.. code-block:: python

   import numpy as np
   from jax.experimental import checkify

   # 200 draws from a Student-t distribution with 2 degrees of freedom
   heavy = jnp.array(np.random.default_rng(0).standard_t(df=2, size=200))
   heavy_data = MetalogInputData.from_values(heavy, DEFAULT_Y, precomputed_quantiles=False)
   ols_params = MetalogParameters(
       boundedness=MetalogBoundedness.UNBOUNDED,
       method=MetalogFitMethod.OLS,
       lower_bound=0.0,
       upper_bound=0.0,
       num_terms=12,
   )
   try:
       fit(heavy_data, ols_params)
   except checkify.JaxRuntimeError as err:
       print(err)  # The metalog failed the feasibility certificate: ...

   m = fit(heavy_data, ols_params.replace(method=MetalogFitMethod.Feasible))

A metalog is certified at four steps, and only there: a fit, a load (``load`` or
``loads``), entry into a joint-model fit (``fit_copula``), and an explicit call of
``assert_certified()``. A metalog made any other way is not certified, even when it
was made from a certified one: one built from coefficients with ``Metalog(params,
a)``, one changed with ``replace``, or one rebuilt from its flattened form with
``jax.tree_util``. Saving doesn't certify either. Evaluating a metalog never runs the
certificate. ``ppf``, ``pdf``, ``cdf``, ``rvs`` and the other methods run only the
cheap grid check, which looks at the density at the probabilities of ``DEFAULT_Y``,
0.001 to 0.999, and can miss a decrease beyond them or between them. ``fit_grid``
doesn't refuse fits either: it marks each one in ``GridResult.feasible``, by the same
certificate (see `Grid Search with JAX vmap`_).

``assert_certified()`` certifies any metalog on request. It returns ``None`` when
the metalog passes, raises ``checkify.JaxRuntimeError`` (with the same message as
``fit``) when the certificate rejects it, and raises ``NotFittedError`` when it has
no coefficients. It works under ``jax.jit`` and ``jax.vmap``:

.. code-block:: python

   from metalog_jax.metalog import Metalog

   # Built from the coefficients of the certified fit above, so not certified itself
   hand_built = Metalog(metalog_params=m.metalog_params, a=m.a)
   hand_built.assert_certified()  # returns None: it passes

The first certifying step at a number of terms and term order in a process compiles
the certificate. On an Apple M3 CPU that adds about 0.7 s at 5 terms, 1.6 s at 9
and 3.4 s at 16 to the first fit or load. Later fits and loads at that number of
terms and term order reuse the compilation, whatever the data, the number of samples
or the bounds. To each of those, the certificate adds about 0.1 ms at 5 terms, 0.3 ms
at 9 and 0.8 ms at 16.

Ordinary Least Squares (OLS)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Closed-form least squares with no regularization. It's the fastest fit method in a
large grid, where ``fit_grid`` marks the invalid fits; ``fit`` raises if the fit
fails the feasibility certificate (see `Certified Fits`_):

.. code-block:: python

   from metalog_jax.base import MetalogInputData, MetalogParameters
   from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
   from metalog_jax.metalog import fit

   metalog_params = MetalogParameters(
       boundedness=MetalogBoundedness.UNBOUNDED,
       method=MetalogFitMethod.OLS,
       lower_bound=0.0,
       upper_bound=0.0,
       num_terms=5
   )

   m = fit(data, metalog_params)

LASSO Regression
~~~~~~~~~~~~~~~~

L1 regularization for sparse solutions. ``fit`` solves the Lasso exactly by
feature-sign search, an active-set method, and leaves the intercept a1
unpenalized; at ``lam=0`` the fit is the least-squares fit:

.. code-block:: python

   from metalog_jax.base import MetalogInputData, MetalogParameters
   from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
   from metalog_jax.metalog import fit
   from metalog_jax.regression.lasso import LassoParameters

   # Configure metalog with Lasso method
   metalog_params = MetalogParameters(
       boundedness=MetalogBoundedness.UNBOUNDED,
       method=MetalogFitMethod.Lasso,
       lower_bound=0.0,
       upper_bound=0.0,
       num_terms=9
   )

   # Specify LASSO hyperparameters
   lasso_params = LassoParameters(
       lam=0.1,               # L1 regularization strength
       num_iters=500,         # maximum active-set steps
       tol=1e-6,              # optimality tolerance
   )

   # Fit with LASSO regression
   m = fit(data, metalog_params, regression_hyperparams=lasso_params)

Grid Search with JAX vmap
-------------------------

Use JAX's ``vmap`` for efficient hyperparameter search:

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from metalog_jax.base import MetalogInputData, MetalogParameters
   from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
   from metalog_jax.metalog import fit, GridResult
   from metalog_jax.regression.lasso import LassoParameters
   from metalog_jax.utils import DEFAULT_Y, ks_distance

   # Create data
   data = MetalogInputData.from_values(rvs, DEFAULT_Y, False)

   # Define fit function for a single L1 penalty
   def fit_with_lasso_penalty(l1_penalty):
       lasso_params = LassoParameters(lam=l1_penalty)
       lasso_metalog_params = MetalogParameters(
           boundedness=MetalogBoundedness.BOUNDED,
           lower_bound=0,
           upper_bound=1,
           method=MetalogFitMethod.Lasso,
           num_terms=11,
       )
       metalog = fit(data, lasso_metalog_params, lasso_params)
       fitted_quantiles = metalog.ppf(data.y)
       ks_dist = ks_distance(data.x, fitted_quantiles)
       return GridResult(metalog=metalog, ks_dist=ks_dist)

   # Grid search over L1 penalties
   l1_penalties = jnp.array([0.0, 0.01, 0.1, 1.0])
   vmapped_lasso_fit = jax.vmap(fit_with_lasso_penalty)
   lasso_results = vmapped_lasso_fit(l1_penalties)

   # The grid holds a batch of models, so printing it gives a summary:
   # Metalog(11 terms, Lasso, bounded; batch of shape (4,), index one model to see
   # its equation). extract_metalog takes one model out, which prints its equation.
   from metalog_jax.grid_search import extract_metalog

   extract_metalog(lasso_results, 0).print()

``fit`` certifies each fit, so under ``vmap`` one infeasible fit raises for the
whole batch. ``metalog_jax.grid_search.fit_grid`` returns every fit instead, whatever
the method, so one bad dataset doesn't fail the batch: ``GridResult.feasible`` marks
which fits are valid distributions, decided exactly by ``check_feasibility``, and has
the same shape as ``ks_dist``. A Feasible fit is marked infeasible when the solver
can't certify it, for example because its data holds a NaN. An infeasible fit's KS
distance doesn't compare two distributions, so pass the marks to
``find_best_config``, which skips infeasible fits only when it is given them;
``extract_best_from_grid`` uses them automatically, and both raise a ``ValueError`` if
no fit is valid:

.. code-block:: python

   from metalog_jax.grid_search import extract_metalog, find_best_config, fit_grid

   lasso_params = MetalogParameters(
       boundedness=MetalogBoundedness.BOUNDED,
       lower_bound=0,
       upper_bound=1,
       method=MetalogFitMethod.Lasso,
       num_terms=11,
   )
   result = fit_grid(data.x, data.y, lasso_params, l1_penalties=l1_penalties)
   best_idx, best_ks = find_best_config(result.ks_dist, result.feasible)
   best = extract_metalog(result, int(best_idx))
   best.print()

Pass ``on_infeasible="raise"`` to raise for an infeasible fit instead. For OLS and
Lasso the message shows which fits; for Feasible it doesn't, but the marks that the
default returns do. For OLS and Feasible, ``fit_grid`` also raises for the whole grid,
whatever ``on_infeasible`` says, if a configuration's basis matrix is rank deficient,
so that its fit isn't unique, as ``fit`` does.

``fit_grid`` is the one grid function: it searches any combination of datasets, L1
penalties and term counts, with any fit method, and everything after ``params`` is
keyword-only. It reads ``x`` as quantiles at ``y`` by default; pass
``precomputed_quantiles=False`` to fit raw samples by their quantiles at ``y``. It
takes its Lasso settings from ``lasso_params`` (``DEFAULT_LASSO_PARAMETERS`` if
omitted), and a grid over ``l1_penalties`` labels its fits ``MetalogFitMethod.Lasso``.

3.0 removes the six specialized grid functions. Each is a ``fit_grid`` call, with
Lasso settings in ``lasso_params``
(``DEFAULT_LASSO_PARAMETERS.replace(num_iters=..., tol=...)`` for the old ``num_iters``
and ``tol``):

- ``fit_grid_datasets(bx, by, params, fit_params)``:
  ``fit_grid(bx, by, params, lasso_params=fit_params)``
- ``fit_grid_hyperparams(data, params, l1)``:
  ``fit_grid(data.x, data.y, params, l1_penalties=l1)``
- ``fit_grid_datasets_hyperparams(bx, by, params, l1)``:
  ``fit_grid(bx, by, params, l1_penalties=l1)``
- ``fit_grid_num_terms(data, params, terms, regression_params)``:
  ``fit_grid(data.x, data.y, params, num_terms=terms, lasso_params=regression_params)``
- ``fit_grid_datasets_num_terms(bx, by, params, terms)``:
  ``fit_grid(bx, by, params, num_terms=terms)``
- ``fit_grid_full(bx, by, params, l1, terms)``:
  ``fit_grid(bx, by, params, l1_penalties=l1, num_terms=terms)``

``fit_grid_datasets``, ``fit_grid_hyperparams`` and ``fit_grid_datasets_hyperparams``
raised for an infeasible fit by default; pass ``on_infeasible="raise"`` to keep that.

Fitting Many Datasets with Feasible
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``fit_grid`` fits a whole batch with ``MetalogFitMethod.Feasible`` in one call.
Datasets whose OLS fit is already valid keep it, and the rest run the feasible solver
in rounds, so each fit costs about its own iterations rather than the slowest fit's;
``GridResult.iterations`` counts them. The solver needs the number of terms fixed when
it compiles, so a grid over ``num_terms`` fits each term count in its own call:

.. code-block:: python

   import jax.numpy as jnp
   from metalog_jax.grid_search import extract_metalog, find_best_config, fit_grid

   # batched_x, batched_y: shape (n_datasets, n_quantiles)
   params = MetalogParameters(
       boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
       lower_bound=0.0,
       upper_bound=0.0,
       method=MetalogFitMethod.Feasible,
       num_terms=10,
   )

   # Fixed number of terms: one vmapped call over all datasets
   result = fit_grid(batched_x, batched_y, params)  # a: (n_datasets, 10)

   # Different numbers of terms: one call per term count
   num_terms_list = [4, 6, 8, 10, 12]
   grid = fit_grid(batched_x, batched_y, params, num_terms=num_terms_list)
   # ks_dist: (n_datasets, 5); a: (n_datasets, 5, 12), zero-padded to 12 terms

   # Best valid term count per dataset, as ready-to-use Metalog objects (12
   # coefficients); find_best_config raises if none of a dataset's fits is valid
   metalogs = []
   for i in range(len(batched_x)):
       best, _ = find_best_config(grid.ks_dist[i], grid.feasible[i])
       metalogs.append(extract_metalog(grid, i, int(best)))

See the :doc:`feasible_fits` tutorial for a full walkthrough.

Goodness of Fit
---------------

Use the Kolmogorov-Smirnov distance to evaluate fit quality:

.. code-block:: python

   import jax.numpy as jnp
   from metalog_jax.utils import ks_distance

   # Two samples from the same distribution
   x = jnp.array([0.1, 0.5, 0.3, 0.7, 0.9])
   y = jnp.array([0.2, 0.4, 0.6, 0.8])
   distance = ks_distance(x, y)

   # Comparing different distributions
   uniform_sample = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])
   skewed_sample = jnp.array([0.05, 0.1, 0.15, 0.2, 0.25])
   distance = ks_distance(uniform_sample, skewed_sample)

Serialization
-------------

Save and load fitted metalog distributions:

.. code-block:: python

   from pathlib import Path
   from metalog_jax.metalog import Metalog

   # Save to JSON file
   m.save(Path("my_metalog.json"))

   # Load from JSON file
   loaded = Metalog.load(Path("my_metalog.json"))

   # Or use string serialization
   json_str = m.dumps()
   loaded = Metalog.loads(json_str)

Loading certifies the model, as a fit does (see `Certified Fits`_): a file that
holds a metalog the feasibility certificate rejects raises
``checkify.JaxRuntimeError``, whichever release saved it. Saving doesn't certify.

A damaged file raises ``ValueError``: one with a repeated key, a number of terms that
doesn't match its coefficients, or a value that is of the wrong type or not finite. A
missing top-level field raises ``KeyError``. ``save`` replaces the file in one step, so
a save that fails leaves the old file as it was. The file keeps its permissions, and a
symbolic link still points to it.

Load a model with the class that saved it. An ``SPTMetalog``'s JSON stores
``alpha`` and no fit method, so ``Metalog.load`` rejects it with a ``ValueError``:

.. code-block:: python

   from metalog_jax.metalog import SPTMetalog

   spt.save(Path("my_spt.json"))
   loaded_spt = SPTMetalog.load(Path("my_spt.json"))

Distribution Methods
--------------------

All metalog distributions (``Metalog`` and ``SPTMetalog``) provide these methods
and properties:

**Methods:**

- ``ppf(y)``: Quantile function (percent point function / inverse CDF)
- ``cdf(q)``: Cumulative distribution function
- ``pdf(x)``: Probability density function
- ``logpdf(x)``: Natural log of the PDF
- ``sf(x)``: Survival function (1 - CDF)
- ``logsf(x)``: Natural log of the survival function
- ``isf(q)``: Inverse survival function
- ``rvs(params)``: Random variable generation
- ``plot(option)``: Visualize the distribution (PDF, CDF, or SF)
- ``save(path)``: Save to JSON file
- ``dumps()``: Serialize to JSON string
- ``print(header=True, q=True, m=True, verbose=False, precision=6, file=None)``:
  Print the fitted quantile function, one term per line. ``header`` prints the first
  line describing the model, ``q`` and ``m`` choose Q(y) and M(y), ``verbose``
  substitutes M(y)'s terms into Q(y), ``precision`` sets the significant digits, and
  ``file`` redirects the output. ``q=False`` with ``m=False``, or ``verbose=True``
  with ``q=False``, raises ``ValueError``.

**Display:**

- ``print(m)`` and ``str(m)``: The model and its quantile function on one line, with
  6 significant digits
- ``repr(m)``: The same line at full precision, so the coefficients parse back
  exactly
- A bare ``m`` in Jupyter: The equation as typeset math (``_repr_latex_``), wrapped
  after every 4 terms

A model traced under ``jax.jit``, ``jax.vmap`` or ``jax.eval_shape``, or a batch of
models such as ``GridResult.metalog``, prints a one-line summary instead of its
equation.

**Properties:**

- ``mean``: Expected value
- ``median``: Median (50th percentile)
- ``var``: Variance
- ``std``: Standard deviation
- ``skewness``: Third standardized moment
- ``kurtosis``: Pearson kurtosis (3 for a normal distribution)
- ``mode``: Most likely value (exact for unbounded metalogs)
- ``num_terms``: Number of terms in the metalog expansion
- ``boundedness``: Boundedness type
- ``lower_bound``: Lower bound value
- ``upper_bound``: Upper bound value

For unbounded metalogs, ``mean``, ``var``, ``std``, ``skewness`` and ``kurtosis``
are exact (closed form, Baucells, Chrisman, Keelin and Xu, 2025). For bounded and
semi-bounded metalogs they're integrals of the quantile function, by quadrature on
the logit scale. A heavy tail can make a semi-bounded metalog's moments infinite: as
in ``scipy.stats``, a mean or variance that doesn't exist is ``inf`` (``-inf`` for
an upper-bounded mean), and a skewness or kurtosis ``nan``.

``cdf`` inverts the quantile function exactly, so ``cdf(ppf(y))`` is ``y`` to
rounding anywhere in (0, 1), and ``rvs`` returns ``ppf(u)`` for continuous uniform
draws ``u``.

**R Compatibility Aliases:**

- ``q(x)``: Alias for quantile function (R metalog compatibility)
- ``p(q)``: Alias for CDF (R metalog compatibility)
- ``d(q)``: Alias for density function (R metalog compatibility)

Derivatives
~~~~~~~~~~~

``cdf`` (and its alias ``p``), ``sf``, ``logsf`` and the density at a value, ``d``,
can be differentiated with ``jax.grad``, ``jax.jacfwd``, ``jax.jacrev`` and
``jax.hessian``, for a ``Metalog`` and an ``SPTMetalog`` alike. The derivative of
``cdf`` in the value is the density:

.. code-block:: python

   import jax

   x = m.ppf(0.9)
   jax.grad(m.cdf)(x)                                   # the density, m.d(x)
   jax.grad(lambda a: m.replace(a=a).cdf(x))(m.a)       # in the coefficients
   jax.hessian(lambda a: m.replace(a=a).cdf(x))(m.a)    # second order

- **With respect to:** the value and the coefficients ``a``. A derivative in a
  bound isn't promised.
- **Orders:** first and second, the mixed second derivative in a value and a
  coefficient included. Second derivatives work as forward over forward and as
  forward over reverse, which ``jax.hessian`` uses. Other compositions of modes and
  third or higher orders aren't promised.
- **Modes:** forward and reverse; the two agree to rounding.
- **Where:** at every coefficient vector whose quantile function increases
  everywhere, whether or not it came from a fit, so an optimiser can move the
  coefficients away from a fit. They hold under ``jax.jit``, for a batch of values
  and for a batch of models under ``jax.vmap``. At an infeasible coefficient vector
  they aren't promised.
- **Outside the support:** below or above the support, exactly on a bound and at an
  infinite value, ``cdf`` and ``sf`` are constant, so their derivatives in the value
  and in the coefficients are 0, for an unbounded metalog at an infinite value too.
  On a bound this is the derivative from outside the support, not the one-sided
  limit from inside. The derivative of ``d`` or ``logsf`` at such a value, where the
  density may be 0 and ``logsf`` ``-inf``, isn't promised, but asking for it doesn't
  raise.
- **NaN:** at a NaN value the derivatives of ``cdf`` and ``sf`` are NaN. In reverse
  mode a NaN value makes the coefficient derivatives of every value in its batch
  NaN, as with any JAX function; ``jax.vmap`` of the derivative of one value keeps
  the values apart.
- **Cost:** a derivative runs the bisection once, as the value does, and then
  evaluates the derivatives of the quantile function at the result. It doesn't
  differentiate the steps of the bisection, so a first derivative costs little more
  than the value: for 10,000 values of a 10-term metalog under ``jax.jit``, about a
  tenth more.

A joint model and its scenarios can be differentiated too: see :doc:`copulas`.

Module Structure
----------------

The library is organized into the following modules:

- ``metalog_jax.base``: Core classes and enumerations

  - ``metalog_jax.base.core``: MetalogBase class
  - ``metalog_jax.base.data``: MetalogInputData and MetalogBaseData
  - ``metalog_jax.base.display``: Text and LaTeX display of fitted models
  - ``metalog_jax.base.enums``: MetalogBoundedness, MetalogFitMethod, MetalogPlotOptions
  - ``metalog_jax.base.parameters``: MetalogParameters, SPTMetalogParameters

- ``metalog_jax.metalog``: Fitting functions and distribution classes

  - ``fit()``: Fit a standard metalog distribution
  - ``fit_spt_metalog()``: Fit an SPT metalog distribution
  - ``Metalog``: Standard metalog class
  - ``SPTMetalog``: SPT metalog class
  - ``GridResult``: Results container for grid search

- ``metalog_jax.regression``: Regression implementations

  - ``metalog_jax.regression.base``: RegressionModel, RegularizedParameters
  - ``metalog_jax.regression.ols``: OLS regression
  - ``metalog_jax.regression.lasso``: LASSO regression

- ``metalog_jax.feasibility``: Feasibility tools of Baucells et al. (2025)

  - ``best_feasible_fit()``: Best feasible coefficients a*
  - ``check_feasibility()``: Exact feasibility test (modes, anti-modes and tails)
  - ``summary_stats()``, ``raw_moment()``: Exact moments of unbounded metalogs

- ``metalog_jax.grid_search``: Vectorized grid search

  - ``fit_grid()``: Grid over datasets, L1 penalties and term counts, with any fit
    method
  - ``find_best_config()``, ``extract_metalog()``: Pick the best fit, skipping
    infeasible ones when given the marks, and extract it

Next Steps
----------

- Work through the :doc:`basic_usage`, :doc:`fitting_grids` and :doc:`feasible_fits`
  tutorials
- Explore the :doc:`api/modules` for detailed API documentation
