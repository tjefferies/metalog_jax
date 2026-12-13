# Quickstart: validating the copula feature

A run guide that proves the feature works end to end. The API is in [contracts/python-api.md](contracts/python-api.md), and the fields are in [data-model.md](data-model.md).

## Prerequisites

- Python ≥ 3.11 and `uv`. Run from the repository root on a `feature/copula-*` branch.
- `uv sync --all-groups` (or `make install`). Don't add any runtime dependency.

## 1. Automated checks (each PR)

| Command | Expected |
|---|---|
| `uv run pytest tests/unit/copula -q` | All pass |
| `uv run pytest tests/integration/test_copula.py tests/property/test_copula_*_properties.py -q` | All pass (Hypothesis `ci` profile, derandomized) |
| `make quality-gate` | Passes. `metalog_jax/copula` has ≥ 95% branch coverage and ≥ 95% docstring coverage on its own. |
| `make ci` | Passes: install, quality gate, build, docs, notebooks, lowest-deps |
| `benchmarks/cpu/run.sh` on `development` and on the branch, same machine | No existing measurement (the same phase, method and sizes) more than 5% slower. A measurement over 5% is run again, and counts only if it's over twice (SC-008). The copula phase meets SC-011 (below). |

## 2. Manual scenarios (interactive `uv run python`)

Each scenario names the spec stories it proves, the inputs and the expected outcome.

1. **Fit and sample (US1).** Draw 5,000 rows from a 3-variable `scipy.stats.multivariate_t` (ρ = 0.6, ν = 5). Map the columns through three increasing transforms (exp, logistic, identity). Fit with `fit_copula(data, MetalogParameters(...)-per-column, variable_ids=[101, 205, 330])`.
   - **Expect:** a model with 3 certified marginals.
   - **Expect:** `rvs` of 10,000 rows has Kendall's τ within ±0.03 of the data's.
   - **Expect:** each column passes a KS test against its marginal.
2. **Densities and CDFs (US1, US4).** Evaluate `logpdf`, `cdf` and `copula_cdf` at 100 interior points for both families.
   - **Expect:** finite log densities, CDFs in [0, 1] and non-decreasing in every coordinate.
   - **Expect:** the t `cdf_with_error` returns `err ≤ 1e-4`, and `p` equals `cdf`.
   - **Expect:** one of the points evaluated alone gives the identical t `cdf`.
   - **Expect:** a t model with d = 25 still returns a `cdf` in [0, 1], the same on a second call, with an error estimate. The 1e-4 isn't promised there.
3. **Pre-fitted marginal (US1).** Fit column 0 alone on 50,000 extra history rows, then pass that fitted metalog as column 0's entry.
   - **Expect:** `model.marginals[0]` is identical to the supplied one.
   - **Expect:** a data value below its lower bound fails, naming column 0.
4. **Save and reload (US2).** `dumps` then `loads` a model and a conditional.
   - **Expect:** identical `logpdf`, `cdf` and `rvs` (same seed).
   - **Expect:** the JSON contains `ranks` but no data values, and each marginal is in the existing metalog JSON format.
5. **Conditioning (US3).** `condition(modes=[EQUAL, INTERVAL, FREE], lower=[14, q90, -inf], upper=[inf, inf, inf])` on the empirical beta model.
   - **Expect:** every `rvs` row has column 0 equal to 14 and column 1 above q90.
   - **Expect:** `ppf([., ., 0.9])` agrees with `cdf` to 1e-10.
   - **Expect:** the same call on the t model fails with the documented `INTERVAL` error.
   - **Expect:** a second, different pattern triggers no new compilation.
6. **Conditioning edges (US3).** On the empirical beta model, with column 0 bounded below by 0:
   - **Expect:** `EQUAL` at 0 fails with the same error as `EQUAL` at −1, and `INTERVAL` (0, ∞) is accepted.
   - **Expect:** `INTERVAL` (−0.2, 5) gives the same results as (0, 5), and the scenario stores −0.2.
   - **Expect:** every mode `FREE` gives the model's own `logpdf`, and marginal `cdf` and `ppf`. So does `INTERVAL` (−∞, ∞) on every variable.
   - **Expect:** every mode `EQUAL` gives `rvs` rows that repeat the values, and `logpdf` 0.
   - **Expect:** an interval above the 1 − 1e-12 quantile of column 1 still gives a `ppf` within a relative 1e-8 of the reference, at p from 0.001 to 0.999. At p = 1 − 1e-6 the `ppf` is finite and inside the interval. An interval with probability below 1e-300 fails.
   - **Expect:** `condition` with (4, 3) arrays matches the 4 conditions taken one at a time.
7. **Streams (US5).** Sample with `HDRPRNGParameters(trial=1)` twice.
   - **Expect:** identical draws.
   - **Expect:** refitting with an added 4th variable (ID 400) leaves the uniform streams of IDs 101, 205 and 330 unchanged.
   - **Expect:** jax.random and HDR fed the same uniforms give the same samples.
   - **Expect:** refitting with the columns reordered (same IDs, same row stream ID) gives identical empirical beta samples with the columns reordered. The t model's uniform streams are unchanged, and its samples may differ.
   - **Expect:** `jax.vmap` of `rvs` over 4 seeds matches the 4 seeds sampled one at a time, exactly, outside a derivative. Inside `jax.jvp` or `jax.grad` they agree within rounding only (research.md R22).
   - **Expect:** a saved file edited to repeat a variable ID, or to hold a negative row stream ID, fails to load with `ValueError`, and `fit_copula` with `row_stream_id=-1` fails with the same error.
   - **Expect:** after the same reordering, a conditioned scenario's uniform streams are unchanged. Its samples aren't required to be identical.
8. **Batching and compilation (US6).** `fit_copula` on (8, 1000, 3).
   - **Expect:** each batch slice has the same ranks, ρ and ν as an individual fit, and marginal coefficients within 1e-7 of the largest coefficient.
   - **Expect:** fitting n = 1,010 after n = 1,000 triggers no new compilation of the copula kernels (`jax.log_compiles` shows none for them). Each column's marginal quantile step does compile for the new n, as the existing fit does, and so do the short eager steps that read the unpadded data before it is padded.
   - **Expect:** the same batch with one NaN in one dataset fails with the error that dataset gives alone, and returns no model.
   - **Expect:** the same batch with one constant column in one dataset fails in the same way, for both families, with an error naming the column.
   - **Expect:** `condition` on the batched model accepts one (3,) condition for all 8 fits, and an (8, 3) array of one condition per fit.

"Identical" and "exactly" mean bit-for-bit on the same backend, platform and library versions.

## 3. Performance acceptance (SC-011)

Run the copula phase of `benchmarks/cpu/run.sh` on the reference laptop (Apple M3, 8 cores, 8 GB) or a comparable machine, at n = 100,000 and d = 20, with one dataset (B = 1). The harness makes a first run, whose time is reported and not limited, then up to 3 timed runs, and the fastest counts. Give the run a time budget (`--minutes`) that reaches every line: a line the harness skips for lack of time counts as not measured. Each line must be ≤ 10 s, for each family:
- fit;
- `rvs` of 10,000;
- `logpdf` at 10,000 points;
- `condition` (setup);
- conditional `rvs` of 10,000;
- conditional `ppf` on a (1,000, d) array;
- `cdf` at 1,000 points, with `err ≤ 1e-4` from `cdf_with_error` for the t family.

Batched fits (B > 1) and GPU runs are timed and reported, with no limit. Record the hardware and numbers in the PR, not in commits.

The lines most at risk, and what to do if one is missed, are in [research.md](research.md#r18-performance-and-benchmarks).
