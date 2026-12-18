"""Joint distributions with metalog marginals and a copula."""

import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Joint Distributions with Copulas

    A metalog describes one uncertain quantity. Decisions usually turn on several
    that move together: a launch that costs more also tends to win more market
    share. Sampling each metalog on its own treats them as independent, and
    understates how often they move together, in the tails most of all.

    A **copula** adds that dependence and keeps each variable's own distribution.
    Sklar's theorem splits any continuous joint distribution into its marginals
    $F_1, \dots, F_d$ and a copula $C$, a joint distribution of uniforms on the unit
    cube: $F(x_1, \dots, x_d) = C(F_1(x_1), \dots, F_d(x_d))$. `metalog_jax.copula`
    fits a metalog to each column, so every variable keeps the shape and bounds a
    metalog gives it, and a copula to the dependence between the columns.

    There are two copula families:

    | Family | What it is | Pick it when |
    |---|---|---|
    | `CopulaFamily.EMPIRICAL_BETA` (the default) | Non-parametric: a smooth version of the data's ranks (Segers, Sibuya and Tsukahara, 2017). | You have enough data to trust its dependence as it is, of any shape, or you want to condition on ranges of values. |
    | `CopulaFamily.STUDENT_T` | Parametric: a correlation matrix and degrees of freedom $\nu$ (Demarta and McNeil, 2005). A small $\nu$ makes extremes occur together. | You have less data, want a compact model you can read, or want dependence that extends past the data. It conditions on exact values only. |

    This notebook fits both families to one dataset, then samples, evaluates,
    conditions, saves and reloads them, and ends with a batch of fits in one call.
    Everything here is in `metalog_jax.copula`, which `import metalog_jax` doesn't
    load: import it explicitly.
    """)
    return


@app.cell
def _():
    import json
    import tempfile
    from pathlib import Path

    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.stats import kendalltau

    from metalog_jax.base import (
        MetalogBoundedness,
        MetalogFitMethod,
        MetalogInputData,
        MetalogParameters,
        MetalogRandomVariableParameters,
    )
    from metalog_jax.copula import (
        ConditionalMetalogCopula,
        ConditionMode,
        CopulaFamily,
        MetalogCopula,
        fit_copula,
    )
    from metalog_jax.metalog import fit
    from metalog_jax.utils import (
        DEFAULT_Y,
        HDRPRNGParameters,
        JaxUniformDistributionParameters,
    )

    return (
        ConditionMode,
        ConditionalMetalogCopula,
        CopulaFamily,
        DEFAULT_Y,
        HDRPRNGParameters,
        JaxUniformDistributionParameters,
        MetalogBoundedness,
        MetalogCopula,
        MetalogFitMethod,
        MetalogInputData,
        MetalogParameters,
        MetalogRandomVariableParameters,
        Path,
        fit,
        fit_copula,
        jax,
        jnp,
        json,
        kendalltau,
        np,
        tempfile,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## The data

    A product launch with three uncertain quantities, 1,500 joint observations:

    - **cost**: the launch cost in millions of dollars, positive and skewed to the
      right;
    - **share**: the first-year market share, between 0 and 1;
    - **growth**: the market's annual growth rate, of either sign.

    The sample comes from a multivariate t distribution with 5 degrees of freedom,
    mapped through three increasing transforms, so the columns are correlated and
    their extremes tend to occur together. Kendall's $\tau$ measures how strongly
    each pair moves together, from the ranks alone.
    """)
    return


@app.cell
def _(kendalltau, np):
    NUM_ROWS = 1500
    names = ["cost", "share", "growth"]

    _rng = np.random.default_rng(2026)
    _correlation = np.array([[1.0, 0.6, 0.4], [0.6, 1.0, 0.5], [0.4, 0.5, 1.0]])
    _normal = _rng.multivariate_normal(np.zeros(3), _correlation, size=NUM_ROWS)
    _t = _normal / np.sqrt(_rng.chisquare(5, size=NUM_ROWS) / 5)[:, None]
    data = np.column_stack(
        [
            np.exp(3.0 + 0.4 * _t[:, 0]),
            1.0 / (1.0 + np.exp(0.5 - 0.5 * _t[:, 1])),
            0.02 + 0.05 * _t[:, 2],
        ]
    )

    def kendall_taus(sample):
        """Kendall's tau of each pair of columns, keyed by the pair's names."""
        return {
            f"{names[i]}-{names[j]}": kendalltau(sample[:, i], sample[:, j]).statistic
            for i in range(3)
            for j in range(i + 1, 3)
        }

    print(f"Data shape: {data.shape}")
    print(f"{'':<8} {'min':>8} {'median':>8} {'max':>8}")
    for _name, _column in zip(names, data.T, strict=True):
        print(
            f"{_name:<8} {_column.min():>8.3f} {np.median(_column):>8.3f}"
            f" {_column.max():>8.3f}"
        )
    print()
    for _pair, _tau in kendall_taus(data).items():
        print(f"Kendall's tau {_pair:<13} {_tau:.3f}")
    return NUM_ROWS, data, kendall_taus, names


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Choosing the marginals

    Each column gets its own marginal entry. Here they are `MetalogParameters`, so
    `fit_copula` fits a metalog to each column with these settings: cost bounded
    below by 0, share bounded in $[0, 1]$, and growth unbounded. A single entry
    would apply to every column, and an entry can also be `SPTMetalogParameters`
    (a three-quantile metalog) or a metalog you have already fitted.

    `variable_ids` gives every variable a fixed, non-negative ID. Its random stream
    is keyed by the ID, not by the column's position, so adding or reordering
    variables leaves the other variables' streams alone. Keep a variable's ID for
    as long as it means the same quantity.
    """)
    return


@app.cell
def _(MetalogBoundedness, MetalogFitMethod, MetalogParameters):
    cost_params = MetalogParameters(
        boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=5,
    )
    share_params = MetalogParameters(
        boundedness=MetalogBoundedness.BOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=1.0,
        num_terms=5,
    )
    growth_params = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=5,
    )
    marginal_entries = [cost_params, share_params, growth_params]
    variable_ids = [101, 205, 330]
    return cost_params, growth_params, marginal_entries, share_params, variable_ids


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Fitting the empirical beta copula

    `fit_copula` fits the marginals and the copula in one call. Fitting is
    deterministic: it needs no random seed, and the same data always gives the same
    model. The empirical beta copula stores the data's ranks (padded to a power of
    two) and no data values.
    """)
    return


@app.cell
def _(data, fit_copula, jnp, marginal_entries, names, variable_ids):
    beta_model = fit_copula(data, marginal_entries, variable_ids)

    print(f"Model:        {type(beta_model).__name__}")
    print(f"Family:       {beta_model.family.name}")
    print(f"Estimator:    {beta_model.estimator.name}")
    print(f"Variables:    {beta_model.dim}, IDs {beta_model.variable_ids.tolist()}")
    print(f"Ranks:        {beta_model.ranks.shape} for {beta_model.num_rows} rows")
    print()
    print(f"{'Marginal':<8} {'10%':>8} {'50%':>8} {'90%':>8}")
    for _name, _marginal in zip(names, beta_model.marginals, strict=True):
        _quantiles = _marginal.ppf(jnp.array([0.1, 0.5, 0.9]))
        print(f"{_name:<8}" + "".join(f" {float(_q):>8.3f}" for _q in _quantiles))
    return (beta_model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Fitting the Student-t copula

    Pass `family=CopulaFamily.STUDENT_T`. The correlation matrix comes from
    Kendall's $\tau$ of each pair of columns, and the degrees of freedom $\nu$ are
    chosen by profile likelihood. Pass `df=` to fix $\nu$ instead. If the estimated
    correlation matrix isn't positive definite it is repaired, and `projected` says
    so. The sample was drawn with correlations 0.6, 0.4 and 0.5 and $\nu = 5$.
    """)
    return


@app.cell
def _(CopulaFamily, data, fit_copula, marginal_entries, np, variable_ids):
    t_model = fit_copula(
        data, marginal_entries, variable_ids, family=CopulaFamily.STUDENT_T
    )

    print(f"Model:        {type(t_model).__name__}")
    print(f"Estimator:    {t_model.estimator.name}")
    print(f"nu:           {float(t_model.df)} ({t_model.df_method.name})")
    print(f"Projected:    {bool(t_model.projected)}")
    print("Correlation:")
    print(np.array2string(np.asarray(t_model.correlation), precision=3))
    return (t_model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Supplying a fitted marginal

    When one variable has a longer history of its own, fit its metalog to that
    history and pass the fitted metalog as its entry. The model uses it unchanged,
    and the dependence still comes from the joint data's ranks. Here cost has
    20,000 rows of history.
    """)
    return


@app.cell
def _(
    DEFAULT_Y,
    MetalogInputData,
    cost_params,
    data,
    fit,
    fit_copula,
    growth_params,
    jnp,
    np,
    share_params,
    variable_ids,
):
    _history = np.exp(3.0 + 0.4 * np.random.default_rng(7).standard_t(5, 20_000))
    cost_metalog = fit(
        MetalogInputData.from_values(jnp.asarray(_history), DEFAULT_Y, False),
        cost_params,
    )
    history_model = fit_copula(
        data, [cost_metalog, share_params, growth_params], variable_ids
    )

    _unchanged = jnp.array_equal(history_model.marginals[0].a, cost_metalog.a)
    print(f"Cost marginal is the supplied metalog: {bool(_unchanged)}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Sampling

    `rvs` draws joint samples, and takes the same `MetalogRandomVariableParameters`
    as a single metalog's `rvs`. With `JaxUniformDistributionParameters`, variable
    $j$ draws from `jax.random.fold_in(PRNGKey(seed), variable_ids[j])`.

    Both models reproduce the data's Kendall's $\tau$ within sampling error.
    """)
    return


@app.cell
def _(
    JaxUniformDistributionParameters,
    MetalogRandomVariableParameters,
    beta_model,
    data,
    kendall_taus,
    np,
    t_model,
):
    jax_draws = MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=0), size=5000
    )
    beta_samples = np.asarray(beta_model.rvs(jax_draws))
    t_samples = np.asarray(t_model.rvs(jax_draws))

    print(f"Samples shape: {beta_samples.shape}")
    print()
    print(f"{'Kendall tau':<14} {'data':>8} {'emp. beta':>10} {'Student-t':>10}")
    _rows = zip(
        kendall_taus(data).items(),
        kendall_taus(beta_samples).values(),
        kendall_taus(t_samples).values(),
        strict=True,
    )
    for (_pair, _tau_data), _tau_beta, _tau_t in _rows:
        print(f"{_pair:<14} {_tau_data:>8.3f} {_tau_beta:>10.3f} {_tau_t:>10.3f}")
    return beta_samples, jax_draws, t_samples


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is what independent sampling misses. In the data, all three variables
    exceed their own 90th percentile together far more often than the 0.1% that
    independent variables would, and both copulas carry that through.
    """)
    return


@app.cell
def _(beta_samples, data, np, t_samples):
    _thresholds = np.quantile(data, 0.9, axis=0)

    def _all_above(sample):
        """Share of rows where every column exceeds its threshold."""
        return float(np.mean(np.all(sample > _thresholds, axis=1)))

    print("P(all three above their 90th percentile)")
    print(f"  independent:    {0.1**3:.4f}")
    print(f"  data:           {_all_above(data):.4f}")
    print(f"  empirical beta: {_all_above(beta_samples):.4f}")
    print(f"  Student-t:      {_all_above(t_samples):.4f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With `HDRPRNGParameters`, the Hubbard Decision Research counter-based
    generator, variable $j$ uses the HDR `variable` coordinate `variable_ids[j]`
    and draw $i$ uses trial `trial + i`. The same parameters always give the same
    draws.

    `copula_rvs` returns the copula samples instead: uniforms in $(0, 1)$ with the
    fitted dependence, before they go through the marginals.
    """)
    return


@app.cell
def _(HDRPRNGParameters, MetalogRandomVariableParameters, beta_model, jnp):
    hdr_draws = MetalogRandomVariableParameters(
        prng_params=HDRPRNGParameters(trial=1), size=5000
    )
    _first = beta_model.rvs(hdr_draws)
    _again = beta_model.rvs(hdr_draws)
    print(f"HDR draws repeat exactly: {bool(jnp.array_equal(_first, _again))}")
    print("First three joint samples:")
    print(_first[:3])
    print("First three copula samples:")
    print(beta_model.copula_rvs(hdr_draws)[:3])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Densities and cumulative probabilities

    `logpdf` and `pdf` give the joint density, and `cdf` the joint cumulative
    probability $P(X_1 \le x_1, \dots, X_d \le x_d)$, each at a batch of points on
    the variables' own scales. `copula_logpdf`, `copula_pdf` and `copula_cdf` take
    points on the uniform scale instead.

    The empirical beta CDF is exact. The Student-t CDF is a numerical integral,
    accurate to 1e-4 for up to 20 variables; `cdf_with_error` returns each
    probability with its error estimate.
    """)
    return


@app.cell
def _(beta_model, jnp, t_model):
    points = jnp.array([[15.0, 0.25, -0.03], [20.0, 0.38, 0.02], [30.0, 0.5, 0.1]])
    uniforms = jnp.array([[0.1, 0.1, 0.1], [0.5, 0.5, 0.5], [0.9, 0.9, 0.9]])

    for _label, _model in [("Empirical beta", beta_model), ("Student-t", t_model)]:
        print(_label)
        print(f"  logpdf      {_model.logpdf(points)}")
        print(f"  cdf         {_model.cdf(points)}")
        print(f"  copula_cdf  {_model.copula_cdf(uniforms)}")

    _probability, _error = t_model.cdf_with_error(points)
    print()
    print(f"Student-t cdf_with_error: p = {_probability}")
    print(f"                        err = {_error}")
    return (points,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Conditioning

    `condition` fixes what you know and returns a scenario: the joint distribution
    of the other variables given that knowledge. Each variable takes a
    `ConditionMode`:

    - `FREE`: not conditioned;
    - `EQUAL`: equal to `lower[j]`;
    - `INTERVAL`: in the interval (`lower[j]`, `upper[j]`], whose ends may be
      infinite.

    Values are on each variable's own scale, and an entry a mode doesn't read can
    hold anything. Here the launch costs 25 million and wins a share above the
    data's 90th percentile, and growth is left free.
    """)
    return


@app.cell
def _(ConditionMode, beta_model, data, jnp, np):
    share_q90 = float(np.quantile(data[:, 1], 0.9))
    scenario = beta_model.condition(
        modes=[ConditionMode.EQUAL, ConditionMode.INTERVAL, ConditionMode.FREE],
        lower=[25.0, share_q90, -jnp.inf],
        upper=[jnp.inf, jnp.inf, jnp.inf],
    )
    print(f"Scenario: {type(scenario).__name__}")
    print(f"90th percentile of share: {share_q90:.4f}")
    return scenario, share_q90


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The scenario samples, evaluates and inverts like a model:

    - `rvs` repeats each `EQUAL` value and keeps each `INTERVAL` variable inside
      its interval;
    - `ppf` and `cdf` are each variable's conditional quantile and CDF, so they
      take and return one column per variable;
    - `logpdf` is the conditional log density of the variables that aren't
      `EQUAL`.

    Given a high share, growth shifts up from its unconditional quantiles.
    """)
    return


@app.cell
def _(beta_model, jax_draws, jnp, scenario, share_q90):
    scenario_samples = scenario.rvs(jax_draws)
    print(f"Cost is always 25:      {bool(jnp.all(scenario_samples[:, 0] == 25.0))}")
    print(
        f"Share is above {share_q90:.4f}: {bool(jnp.all(scenario_samples[:, 1] > share_q90))}"
    )
    print()

    _levels = jnp.array([0.1, 0.5, 0.9])
    _conditional = scenario.ppf(jnp.tile(_levels[:, None], (1, 3)))
    _unconditional = beta_model.marginals[2].ppf(_levels)
    print(f"{'Growth quantile':<16} {'given scenario':>15} {'unconditional':>14}")
    for _level, _given, _alone in zip(
        _levels, _conditional[:, 2], _unconditional, strict=True
    ):
        print(f"{float(_level):<16.1f} {float(_given):>15.4f} {float(_alone):>14.4f}")

    _point = jnp.array([[25.0, 0.6, 0.05]])
    print()
    print(f"Conditional cdf at {_point[0].tolist()}: {scenario.cdf(_point)[0]}")
    print(f"Conditional logpdf there:          {scenario.logpdf(_point)[0]:.4f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Conditioning the Student-t copula

    The Student-t copula conditions on exact values only, which keeps the result a
    Student-t distribution. It rejects every `INTERVAL` mode, and its error points
    you to the empirical beta family.
    """)
    return


@app.cell
def _(ConditionMode, jax_draws, jnp, share_q90, t_model):
    t_scenario = t_model.condition(
        modes=[ConditionMode.EQUAL, ConditionMode.FREE, ConditionMode.FREE],
        lower=[25.0, -jnp.inf, -jnp.inf],
        upper=[jnp.inf, jnp.inf, jnp.inf],
    )
    print(f"Scenario: {type(t_scenario).__name__}")
    print(
        f"Median share and growth given cost 25: {t_scenario.ppf(jnp.full((1, 3), 0.5))[0, 1:]}"
    )
    print(f"First two samples:\n{t_scenario.rvs(jax_draws)[:2]}")
    print()

    try:
        t_model.condition(
            modes=[ConditionMode.EQUAL, ConditionMode.INTERVAL, ConditionMode.FREE],
            lower=[25.0, share_q90, -jnp.inf],
            upper=[jnp.inf, jnp.inf, jnp.inf],
        )
    except ValueError as _error:
        print(f"ValueError: {_error}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Saving and loading

    `dumps` writes a model or a scenario to a JSON string, and `loads` reads it
    back; `save` and `load` do the same with a file. `MetalogCopula.loads` and
    `MetalogCopula.load` return the right family, as do the
    `ConditionalMetalogCopula` methods for a scenario. Each marginal is stored in
    the metalog JSON format, and the empirical beta copula stores its ranks: the
    file holds no data values.

    A reloaded model gives identical results.
    """)
    return


@app.cell
def _(
    ConditionalMetalogCopula,
    MetalogCopula,
    Path,
    beta_model,
    jax_draws,
    jnp,
    json,
    points,
    scenario,
    t_model,
    tempfile,
):
    _text = beta_model.dumps()
    _restored = MetalogCopula.loads(_text)
    print(f"Saved fields: {list(json.loads(_text))}")
    print(f"Reloaded:     {type(_restored).__name__}")
    print(
        "Identical samples, logpdf and cdf:",
        bool(jnp.array_equal(_restored.rvs(jax_draws), beta_model.rvs(jax_draws)))
        and bool(jnp.array_equal(_restored.logpdf(points), beta_model.logpdf(points)))
        and bool(jnp.array_equal(_restored.cdf(points), beta_model.cdf(points))),
    )

    with tempfile.TemporaryDirectory() as _folder:
        _model_path = Path(_folder) / "launch_t_copula.json"
        t_model.save(_model_path)
        _t_restored = MetalogCopula.load(_model_path)

        _scenario_path = Path(_folder) / "launch_scenario.json"
        scenario.save(_scenario_path)
        _scenario_restored = ConditionalMetalogCopula.load(_scenario_path)

    print()
    print(f"Reloaded:     {type(_t_restored).__name__}")
    print(
        "Identical cdf:",
        bool(jnp.array_equal(_t_restored.cdf(points), t_model.cdf(points))),
    )
    print(f"Reloaded:     {type(_scenario_restored).__name__}")
    print(
        "Identical samples:",
        bool(
            jnp.array_equal(_scenario_restored.rvs(jax_draws), scenario.rvs(jax_draws))
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Fitting a batch of datasets

    A $(B, n, d)$ array fits $B$ datasets in one call, and returns a batched model
    whose every leaf has a leading axis of $B$. Each fit in the batch is the fit of
    its dataset alone. Call a batched model's methods through `jax.vmap`; only
    `condition` takes the batched model directly, and returns a batched scenario.

    Here the batch is four bootstrap resamples of the data, which show how much the
    joint probability at a point, and growth's conditional median, move with the
    sample.
    """)
    return


@app.cell
def _(
    ConditionMode,
    NUM_ROWS,
    data,
    fit_copula,
    jax,
    jnp,
    marginal_entries,
    np,
    points,
    share_q90,
    variable_ids,
):
    _rows = np.random.default_rng(11).integers(0, NUM_ROWS, size=(4, NUM_ROWS))
    bootstrap = data[_rows]
    bootstrap_models = fit_copula(bootstrap, marginal_entries, variable_ids)
    print(f"Batch shape:  {bootstrap.shape}")
    print(f"Ranks shape:  {bootstrap_models.ranks.shape}")

    _probabilities = jax.vmap(lambda model: model.cdf(points[1]))(bootstrap_models)
    print(f"cdf at {points[1].tolist()} per resample: {_probabilities}")

    # One condition shared by every fit in the batch
    _scenarios = bootstrap_models.condition(
        modes=[ConditionMode.EQUAL, ConditionMode.INTERVAL, ConditionMode.FREE],
        lower=[25.0, share_q90, -jnp.inf],
        upper=[jnp.inf, jnp.inf, jnp.inf],
    )
    _medians = jax.vmap(lambda s: s.ppf(jnp.full((3,), 0.5)))(_scenarios)
    print(f"Conditional median growth per resample: {_medians[:, 2]}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The joint probability hardly moves between resamples, but the conditional
    median does. Few rows have a cost near 25 and a share in the top 10%, so that
    scenario rests on little data. The empirical beta copula is least certain where
    a condition reaches into the data's tails, and a bootstrap like this one shows
    by how much.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Summary

    - `fit_copula(data, marginals, variable_ids)` fits a metalog to each column and
      a copula to the dependence, deterministically. Each column takes metalog
      settings or a metalog you've already fitted.
    - The empirical beta copula follows the data's ranks and conditions on exact
      values and intervals. The Student-t copula is a correlation matrix and
      $\nu$, and conditions on exact values only.
    - `rvs` samples with `jax.random` or the HDR generator, each variable on the
      stream of its ID. `logpdf`, `pdf`, `cdf` and the `copula_*` methods evaluate
      the model.
    - `condition` returns a scenario with `rvs`, `ppf`, `cdf` and `logpdf`.
    - `dumps`/`loads` and `save`/`load` round-trip models and scenarios exactly,
      without the data.
    - A $(B, n, d)$ array fits $B$ datasets in one call.
    """)
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
