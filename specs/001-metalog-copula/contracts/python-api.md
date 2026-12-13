# Contract: `metalog_jax.copula` Python API

Everything here is exported through `metalog_jax.copula.__all__` (populated in the last PR), except the `MarginalEntry` type alias (see Fitting). The package root never imports the subpackage. Array arguments accept Python lists and tuples, NumPy arrays and JAX arrays. Every numerical method works under `jax.jit` and `jax.vmap`. Value checks raise through `assert_condition`: a `checkify` error under transforms, and an ordinary exception on a direct call. A rejected call never returns a result.

**"Identical"** in this contract means bit-for-bit equal on the same backend (CPU or GPU), platform and library versions. Across backends or versions, results agree within the documented tolerances (research.md R22).

## Fitting

```python
fit_copula(
    data,                     # (n, d) or (B, n, d); finite; d >= 2
    marginals,                # MarginalEntry, or a length-d sequence of MarginalEntry
    variable_ids,             # length-d list, tuple or integer array of distinct non-negative ints
    *,
    family: CopulaFamily = CopulaFamily.EMPIRICAL_BETA,
    df: float | None = None,  # STUDENT_T only: fixed ν > 0; None = profile likelihood
    row_stream_id: int | None = None,  # EMPIRICAL_BETA only; default max(variable_ids) + 1
) -> EmpiricalBetaMetalogCopula | StudentTMetalogCopula
```

- `MarginalEntry = MetalogParameters | SPTMetalogParameters | MetalogBase`: a type alias that documents the accepted input. It can be imported from `metalog_jax.copula.fit`, but it isn't exported from `metalog_jax.copula` (it isn't in `__all__`). See [data-model.md](../data-model.md#marginal-entry-input-only).
- **Batched input:** a (B, n, d) input returns a batched model whose leaves have a leading B axis. Pre-fitted marginals broadcast across B. A batched fit is all or nothing: if any dataset fails a check in the Raises table, the call raises the error that dataset gives alone, and no partly valid batch is returned. On a direct call the batch is `jax.vmap` of the 2-D marginal step and then of the copula step; when the batch fails, the datasets are checked and fitted alone, in order, and the first that fails raises its own error. Inside a transform the datasets are fitted one after another (`lax.map` of the checkified 2-D fit), and the caller's `checkify.checkify` gets one error for the batch. Each column's marginal is fitted by the same single-variable fit as in a 2-D fit, not through `fit_grid` (research.md R16).
- **Estimator:** set by the family (`EMPIRICAL_RANKS` or `KENDALL_TAU_B`), and stored on the model.
- **Determinism:** identical inputs give identical models, and no key is needed.
- **Batch equality:** each slice of a batched fit has copula parameters (ranks, ρ, ν) identical to the individual fit, and marginal coefficients within 1e-7 of the largest coefficient.
- **Transforms:** `fit_copula` works under `jax.jit` (wrap it in `checkify.checkify`, with `family` static) and under `jax.vmap` over `data`. Shape errors raise `ValueError` at trace time, and value errors surface as checkify errors (research.md R16).
- **Compilation:** row counts in the same power-of-two band reuse the copula's compiled code, and so do new data values, variable IDs, seeds, conditioning patterns, and condition values and bounds. These choices may compile anew, and each docstring says which apply to it: the number of query points, the sample size, the batch size B, the number K of conditions in a batch, d, the family, the random source (jax.random or HDR), the number of seeds or HDR coordinates under `jax.vmap` of `rvs`, each column's marginal entry kind (`MetalogParameters`, `SPTMetalogParameters` or a fitted metalog), each marginal's bounds type, number of terms, fit method and term order, an input array's dtype (or weak type), and whether `df` or `row_stream_id` is given. Whether `df` is given also sets the static `df_method`, so a model fitted with `df` and one fitted without it compile their methods apart. Each column's marginal fit compiles as the existing single-variable fit does: its quantile step compiles once per distinct n. A new n inside a band compiles that step and the short eager steps that read the unpadded (n, d) data before it is padded (the finite and constant-column checks, the column slices, a supplied marginal's support check, the padding itself), and none of the copula's kernels (the exception recorded in plan.md § Complexity Tracking).
- **Variable order:** each column's marginal is fitted on its own, so reordering the columns (with their entries and IDs) gives the same marginals in the new order.

**Raises**:

| Condition | Error |
|---|---|
| `data.ndim` not 2 or 3, d < 2, `len(marginals)` ≠ d, `len(variable_ids)` ≠ d, IDs not distinct or negative, `row_stream_id` negative or equal to an ID, `df` given for `EMPIRICAL_BETA`, `row_stream_id` given for `STUDENT_T`, `df` ≤ 0 | `ValueError` (the same errors `loads` raises for a file with bad IDs) |
| Non-finite data; a constant column (every row has the same value), for either family and for a fitted or a supplied marginal (the message names the column); data outside a supplied pre-fitted marginal's support (the message names the column) | `ValueError` on a direct call, through `assert_condition(..., error=ValueError)`, and a checkify error under `jax.jit` or `jax.vmap` |
| Fewer rows than a fitted column's `num_terms`, or n < 2 | `ValueError` (the message names the column) |
| `marginals` neither a `MarginalEntry` nor a sequence of them (for example `None`, a number or a string) | `TypeError`, also raised when the call is traced |
| An entry of no accepted kind (not a `MetalogParameters`, `SPTMetalogParameters` or `MetalogBase`) | `TypeError` (the message names the column), also raised when the call is traced |
| A marginal that fails the feasibility certificate (the message names the column) | the library's infeasibility error |

## `MetalogCopula` (both families)

| Member | Signature | Returns |
|---|---|---|
| `marginals` | property | `tuple[MetalogBase, ...]` |
| `dim`, `family`, `estimator`, `variable_ids` | properties | as in the data model |
| `logpdf(x)` | `x: (..., d)` | `(...)` joint log density. Finite inside the support, −∞ outside. |
| `pdf(x)` | `x: (..., d)` | `(...)` = `exp(logpdf(x))` |
| `cdf(x)` | `x: (..., d)` | `(...)` joint CDF in [0, 1]. For Student-t it's numerical: within an absolute 1e-4 for 2 ≤ d ≤ 20, and best-effort above d = 20, where `cdf_with_error` reports the estimate. It's deterministic at every d, and a point gives the identical result alone or inside a batch. |
| `copula_logpdf(u)` | `u: (..., d)` in (0,1) | `(...)` |
| `copula_pdf(u)` | `u: (..., d)` | `(...)` |
| `copula_cdf(u)` | `u: (..., d)` | `(...)` |
| `rvs(rv_params)` | `MetalogRandomVariableParameters` | `(size, d)` joint samples |
| `copula_rvs(rv_params)` | same | `(size, d)` uniforms with the fitted dependence |
| `condition(modes, lower, upper)` | each `(d,)`, or `(K, d)` for a batch of K conditions. On a batched model of B fits: `(d,)`, shared by all, or `(B, d)`, one per fit. `modes` takes `ConditionMode` values. `EQUAL` reads `lower`. `INTERVAL` is `(lower, upper]` with ±∞ allowed. Values and bounds are on each variable's original scale. | the family's `ConditionalMetalogCopula`, batched when the input is. Each slice matches conditioning on that condition alone. A new pattern never compiles anew. |
| `dumps()` / `loads(s)` | `loads` is a classmethod on `MetalogCopula` that dispatches on family | `str` / model |
| `save(path)` / `load(path)` | `pathlib.Path` | `None` / model |

**Sampling streams:**
- **HDR:** variable j uses the HDR `variable` coordinate `variable_ids[j]`, and draw i uses trial `trial + i`.
- **jax.random:** variable j uses `jax.random.fold_in(PRNGKey(seed), variable_ids[j])`.
- **Empirical beta row choice:** uses `row_stream_id` in the same way.
- **Identical uniforms** give identical samples with either PRNG.
- **Batches:** `rvs` and `copula_rvs` work under `jax.vmap` over the seed and over the HDR coordinates, with `size` static. Outside a derivative, each batched result is identical to sampling with that seed alone. Inside `jax.jvp` or `jax.grad`, samples, batched or not, agree with the same seed sampled alone outside the derivative within rounding only (research.md R22).
- **Safe range:** stream uniforms are clamped to [`_UniformClamp.EPS`, 1 − EPS], and the copula-scale value is kept in the same range before the marginal quantile, so no sample is infinite. For an `INTERVAL` variable of a conditioned scenario, the range widens to take in the interval, as logits [min(−logit(EPS), lower), max(logit(EPS), upper)] capped at ±`_LogitScale.BOUND`, so samples stay inside the interval.
- **Adding a variable** leaves the others' uniform streams unchanged. The samples can still change: the dependence is refitted, and the default `row_stream_id` moves when the new ID is the largest. Pass `row_stream_id` to keep the row choices fixed.
- **Reordering the variables** (same data, IDs and row stream ID) leaves every uniform stream unchanged in both families. Empirical beta: the samples are identical too, with the columns reordered. Student-t: the samples may change, because its sampling construction depends on variable order, and the `rvs` docstring says so. For a conditioned scenario of either family only the streams are guaranteed: its samples may change, and the conditional `rvs` docstring says so (FR-018, research.md R14).

**Student-t only:**

| Member | Signature | Returns |
|---|---|---|
| `cdf_with_error(x)` | `x: (..., d)` | `(p, err)`, each `(...)`. `p` is identical to `cdf(x)`. `err` is the integration error estimate (3 × the standard error across lattice shifts). |
| `copula_cdf_with_error(u)` | `u: (..., d)` | `(p, err)` |
| `correlation`, `df`, `df_method`, `projected` | properties | as in the data model |

**Empirical beta only:** `ranks`, `mask`, `num_rows`, `num_padded_rows` and `row_stream_id` are properties.

## `ConditionalMetalogCopula`

| Member | Signature | Returns |
|---|---|---|
| `parent`, `modes`, `lower`, `upper` | properties | as given |
| `rvs(rv_params)` | `MetalogRandomVariableParameters` | `(size, d)`. `EQUAL` columns repeat their value. `INTERVAL` columns lie within their interval. |
| `logpdf(x)` | `x: (..., d)` (`EQUAL` entries ignored) | `(...)` conditional log density of the non-`EQUAL` variables. Finite inside the conditioned support, −∞ outside it. 0 when every variable is `EQUAL`. Equal to the model's `logpdf` when every variable is `FREE`. |
| `pdf(x)` | same | `(...)` |
| `cdf(x)` | `x: (..., d)` | `(..., d)` per-variable conditional CDF. `EQUAL` columns are a step at the value. |
| `ppf(p)` | `p: (..., d)` in (0,1) | `(..., d)` per-variable conditional quantile. `EQUAL` columns return the value. |
| `dumps()` / `loads(s)`, `save` / `load` | as for models. `loads` validates the conditions again. A batched scenario can't be serialized (`ValueError`). | round trip with identical outputs |

**Sampling streams:** as for the model. Each non-`EQUAL` variable draws from its ID's stream, the empirical beta row choice draws from the row stream, and an `EQUAL` variable draws nothing.

**Special cases:**
- **Every variable `FREE`:** the scenario equals the unconditional model, within the documented tolerances. For the empirical beta family, an `INTERVAL` from −∞ to +∞ gives the same results as `FREE`, and is stored as given. Student-t rejects it, as it rejects every `INTERVAL`.
- **Every variable `EQUAL`:** allowed. `rvs` repeats the values, and `logpdf` is 0.

**Accuracy** (empirical beta): every mode is exact, computed from the closed form. While the probability of the interval conditions together, given the `EQUAL` conditions, is at least 1e-12, `ppf` at p from 0.001 to 0.999 is within a relative 1e-8 of an independent reference, and `cdf` within 1e-10. For p outside 0.001 to 0.999, `ppf` stays valid (finite, inside the interval, non-decreasing in p): its copula-scale value is kept inside [`_UniformClamp.EPS`, 1 − EPS], widened to take in the interval for an `INTERVAL` variable, and accuracy is best-effort. Below an interval probability of 1e-12, down to the 1e-300 limit, results stay valid (samples inside every interval, finite densities, CDFs in [0, 1] and non-decreasing) and accuracy is best-effort. Student-t: `EQUAL` conditioning is exact.

**Raises at `condition()`** (`ValueError` on a direct call, a checkify error under `jax.jit` or `jax.vmap`), and again at `loads`:
- an `EQUAL` value outside its marginal's support, or exactly on one of its bounds. The support is open at each finite bound, and a bound is still valid as the end of an `INTERVAL`;
- an `INTERVAL` with lower ≥ upper, or entirely outside the support. An interval that partly overlaps the support is clipped silently, not rejected, and the scenario keeps the bounds as given;
- empirical beta: `INTERVAL` conditions whose joint probability, given the `EQUAL` conditions, is below 1e-300. `EQUAL` conditions alone are never rejected for being in a tail. The 1e-300 is documented behavior, and won't be raised without a breaking change;
- Student-t: any `INTERVAL` mode, whatever its bounds, with a message pointing to the empirical beta family;
- a mode that isn't one of the three `ConditionMode` values.

`modes`, `lower` or `upper` of a shape the `condition` row doesn't list raise `ValueError` when the call is traced.

**Memory** (FR-015): no method's working memory grows with the number of query points. `logpdf`, `pdf` and the Student-t methods don't grow with n either. The empirical beta `cdf`, `copula_cdf`, and the conditional `cdf` and `ppf` read one rank-lattice window per query and variable, so their working memory grows with √n_pad (research.md R21), and no faster.

## Tolerances

This table is what "within the documented tolerances" means in the spec. The values are initial: the PR that adds each test confirms or tightens its value, and explains it in the test's comment. A value is loosened only with a stated reason, in the same PR as this table's update. The same tolerances apply across backends and library versions, where bit-for-bit equality isn't promised.

| Result | Reference | Tolerance |
|---|---|---|
| Everything this contract calls "identical" | The same call repeated, reloaded, or taken alone, on one backend, platform and set of library versions | Bit-for-bit (research.md R22) |
| Empirical beta `copula_logpdf` and `logpdf` | NumPy reference (`scipy.stats.beta`) | Absolute 1e-8 on the log density |
| Empirical beta `copula_cdf` and `cdf` | NumPy reference (`scipy.special.betainc`, row by row) | Absolute 1e-10 |
| Uniform copula margins: C(1, …, u, …, 1) = u | Closed form | Absolute 1e-10 on data without ties. With ties the average ranks make the margins close to uniform, not exactly uniform, and the KS property test covers them. |
| Copula density integrates to 1 (d = 2) | Quadrature | Absolute 1e-6, set by the quadrature |
| Empirical beta conditional `ppf`, p from 0.001 to 0.999, interval probability ≥ 1e-12 | NumPy reference with `scipy.optimize.brentq` | Relative 1e-8 (FR-023) |
| Empirical beta conditional `cdf`, interval probability ≥ 1e-12 | NumPy reference | Absolute 1e-10 (FR-023) |
| Empirical beta conditional `logpdf` | NumPy reference | Absolute 1e-8 on the log density |
| A scenario with every mode `FREE`, or whole-line intervals | The unconditional model and its marginals | `logpdf`: absolute 1e-8. `cdf`: absolute 1e-10. `ppf`: relative 1e-8. |
| Student-t `copula_logpdf` and `logpdf` | `scipy.stats.multivariate_t` with t marginals | Absolute 1e-8 on the log density |
| Student-t `EQUAL` conditional `cdf`, `ppf` and `logpdf` | Index-sliced NumPy reference (Kotz & Nadarajah 2004) | `cdf`: absolute 1e-10. `ppf`: relative 1e-8. `logpdf`: absolute 1e-8. |
| Student-t `cdf` and `copula_cdf`, 2 ≤ d ≤ 20 | `scipy.stats.multivariate_t(...).cdf`, Dunnett–Sobel at d = 2 | Absolute 1e-4 (FR-024) |
| Batched fit against single fits | The same dataset fitted alone | Copula parameters bit-for-bit. Marginal coefficients within 1e-7 of the largest coefficient (FR-011). Outputs within the tolerance of their own row here, or looser where the coefficient difference requires, with the reason in the test's comment. |
| Marginal `_ppf_logit` | `ppf(sigmoid(t))` where y = sigmoid(t) doesn't round. In the tails, a NumPy evaluation of the quantile function at the logit (Keelin 2016). | Relative 1e-8 |
| Marginal `_logpdf_logit` | `logpdf(sigmoid(t))` where y doesn't round. In the tails, the same NumPy evaluation. | Absolute 1e-8 on the log density |
| Marginal round trip `_cdf_logit(_ppf_logit(t))` = t, \|t\| ≤ 600, where the value doesn't round to a finite bound (research.md R20) | t | Relative 1e-12, and absolute 1e-12 for t near 0. The bisection narrows to the float64 spacing of t; about 4e-16 measured. |
| Rank-lattice chain (`_lattice.beta_cdf_window`, `gather_ranks`): I_u and 1 − I_u at every lattice point, n_pad ∈ {64, 4,096, 131,072}, u from 1e-12 to 1 − 1e-12 given as logits | `scipy.special.betainc` and `betaincc`; uⁿ and (1 − u)ⁿ at the integer chain ends | Relative 1e-10, plus absolute 1e-30 for what the window drops (research.md R21). The per-model constants: absolute 1e-11 at their closed-form ends. |
| Statistical checks (Kendall's τ of samples, KS of margins, recovery of ρ and ν) | The data, the marginal, the true parameters | Sampling error at fixed seeds: τ within ±0.03 at 5,000 rows and 10,000 draws. The other thresholds are set and explained in their tests. |

The private special functions and the rank lattice have their own tolerances, against scipy, in research.md R1–R3 and R21.

## Enums

`CopulaFamily`, `DependenceEstimator`, `DegreesOfFreedomMethod` and `ConditionMode`, all `CustomIntEnum`. See [data-model.md](../data-model.md#public-enums-customintenum-serialized-by-integer-value).

## Compatibility guarantees

- **Nothing existing changes:** no existing public name, default, accepted input or JSON format.
- **Import cost:** `import metalog_jax` doesn't load `metalog_jax.copula`.
- **Marginal library:** two private methods are added to `MetalogBase` (`_ppf_logit`, `_logpdf_logit`; research.md R20). No existing method, result or default changes.
- **Release:** a minor version, 3.1.0.
