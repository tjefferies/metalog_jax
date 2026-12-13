# Feature Specification: Copulas with Metalog Marginals

**Feature Branch**: `001-metalog-copula`

**Created**: 2026-12-09

**Status**: Draft

**Input**: User description: "using SPEC_COPULA.md". This is the copula design settled in the 2026-12-09 grilling session and recorded in SPEC_COPULA.md and ISSUE_COPULA.md.

## Clarifications

### Session 2026-12-09

- Q: What maximum absolute error should the Student-t joint CDF guarantee? → A: Absolute error ≤ 1e-4, using one fixed integration lattice size.
- Q: Should users be able to see the error estimate for each Student-t joint CDF result? → A: Yes. The cumulative probability returns probabilities only, and a separate operation returns each probability with its error estimate.
- Q: When fitting a joint model, can a user pass in metalog marginals they already fitted, instead of having every column fitted from the joint data? → A: Either, per column. Each column takes fit settings (full-metalog or three-quantile) or an already-fitted metalog. The copula always takes its ranks from the joint data.
- Q: What is the largest data size (rows n, variables d) that v1 must fit and evaluate within a few seconds on a laptop CPU? → A: n ≤ 100,000 and d ≤ 20. Larger data still works, and is documented as slower.
- Q: At up to 100,000 rows, should the Student-t correlation still use the exact Kendall's tau, computed with a faster O(n log n) algorithm, instead of estimating it from a subsample of rows? → A: Yes. Exact tau-b with Knight's O(n log n) algorithm: deterministic, and matches scipy.
- Q (raised by the constitution check during planning): How does each variable get a stable random-stream identifier, given Principle V forbids keying streams by position? → A: Required `variable_ids`, a length-d sequence of distinct non-negative integers (a list, tuple or integer array), stored on the model as an integer array and serialized. Each variable's stream is keyed by its ID: the HDR `variable` coordinate, or `jax.random.fold_in` with the ID. The empirical beta row choice uses a stored `row_stream_id`, defaulting to max(variable_ids) + 1. This replaces the earlier position-based `variable + j` assignment.
- Q: When B datasets are fitted in one batched call, must each result be bit-for-bit identical to fitting that dataset alone, or only equal within the marginal solver's precision? → A: Copula parameters (ranks, ρ, ν) MUST be identical. Marginal coefficients MUST agree to within 1e-7 of the largest coefficient (the existing Feasible solver's documented tolerance across batch sizes), and every output MUST agree within the matching tolerance.
- Q: Should the number of query points and the sample size be allowed to trigger a new compilation, as they do everywhere else in the library, or must the copula pad them to a fixed set of sizes too? → A: Only data-driven sizes (the row count n) are padded. The number of query points, the sample size, the batch size B and the dimension d are chosen by the caller, and may compile anew, as in the existing library.
- Q: What should the "near-impossible condition" threshold measure: the probability of the condition for interval conditions only, or also the density for exact-value conditions, and on which scale? → A: Only interval conditions are checked. A condition is rejected when the probability of all its interval conditions together, given its exact-value conditions, is below 1e-300. Exact-value conditions are never rejected beyond the support check. The rule applies to the empirical beta family only, since Student-t conditions are equality-only.
- Q: When an interval condition only partly overlaps a variable's possible range, should it be clipped to the range or rejected? → A: Clipped silently. The condition describes the same event, and the scenario stores the bounds as given.
- Q: When every variable is conditioned on an exact value, leaving nothing random, what should the conditioned scenario do? → A: It's allowed. Samples repeat the given values, each variable's CDF and quantile follow the exact-value rules (a step at the value, and the value itself), and the log density over zero free variables is 0.

### Session 2026-12-10

- Q: When the spec says results are "identical", "deterministic" or reproduced "exactly", does that mean bit-for-bit equal on the same backend and library versions, or equal everywhere? → A: Bit-for-bit on the same backend (CPU or GPU), platform and library versions. Across backends or versions, results agree only within the documented numerical tolerances.
- Q: Which operations should have a time limit in the performance criterion, beyond fitting, sampling, density evaluation and the Student-t joint CDF? → A: Add conditioning setup, 10,000 conditional samples, 1,000 conditional quantiles and 1,000 empirical beta joint CDF points, each within the same 10 seconds. SC-011 is for one dataset on CPU. Batched fitting (B > 1) and GPU performance have no target in v1.
- Q: For a Student-t model with more than 20 variables, what should the joint cumulative probability promise? → A: The 1e-4 absolute error is guaranteed for 2 to 20 variables. Above 20 the result is still returned and deterministic, but its accuracy is best-effort: the docs say so and point users to the error-estimate operation. Speed beyond the design scale (n > 100,000 or d > 20) is unbounded: it works, and no limit is promised.
- Q: When a variable is conditioned on an exact value that sits exactly on one of its bounds, should that be rejected or accepted? → A: Rejected with the same clear error as a value outside the range. A bounded variable's support is the open interval, so an exact value must lie strictly inside it. A bound is still valid as the end of an interval condition.
- Q: When an interval condition is deep in a tail, must conditional results still meet the usual accuracy (quantiles within a relative error of 1e-8, cumulative probabilities within 1e-10)? → A: Yes, while the probability of all interval conditions together, given any exact-value conditions, is at least 1e-12. Below that, down to the 1e-300 rejection limit, results stay valid (samples inside every interval, finite densities, cumulative probabilities between 0 and 1 and non-decreasing), but accuracy is best-effort and documented as such.
- Q: When variables are only reordered (same data, same IDs, same row stream ID, nothing added or removed), must the joint samples stay the same apart from the column order, for each copula family? → A: Empirical beta: yes, samples are guaranteed unchanged, with the columns permuted. Student-t: no, only the uniform streams are guaranteed; its samples may change, because its sampling construction depends on variable order, and the docs say so.
- Q: When variables are only reordered, must an empirical beta model's conditional samples also stay bit-for-bit the same, as its unconditional joint samples do? → A: No. The bit-for-bit guarantee covers the joint model's sampling only. For a conditioned scenario only the uniform streams are guaranteed under reordering: conditional samples may differ, because the row weights are summed in column order, and the docs say so.
- Q: When a data column is constant (every row has the same value), what should fitting a joint model do? → A: Reject it for both families, with a clear error naming the column. In a batch, the whole batched fit fails, as for the other data checks.
- Q: Must a negative row stream ID be rejected, in the same way as a negative variable ID? → A: Yes. The row stream ID must be a non-negative integer, distinct from every variable ID. A negative one is rejected with the same clear error, when fitting and when loading.

### Session 2026-12-11

- Q: Must the empirical beta copula's margins be exactly uniform when the data has ties? → A: No. They are exactly uniform for data without ties only. With ties the model is the average-rank empirical beta copula: its margins are close to uniform but not exactly (errors of 0.05 to 0.07 were measured on heavily tied data with n = 30), while its density still integrates to 1 and its CDF is still a valid CDF. The identity behind uniform margins holds for the integer ranks 1 to n only, and Segers, Sibuya & Tsukahara (2017) assume no ties.
- Q: FR-019 keeps every sample's copula-scale logit within ±logit(1 − EPS) ≈ ±36.7, but FR-021, FR-023 and SC-004 require samples inside every interval down to the 1e-300 limit, and a tail interval below about 1e-16 lies entirely past that range. Which wins? → A: The interval. For an interval variable the safe range widens to take in its interval: [min(−L, logit of the lower end), max(L, logit of the upper end)], with L = logit(1 − EPS), capped at ±700, the logit-scale limit. Unconstrained variables keep ±L, and exact-value variables draw nothing. This applies to conditional sampling and to the conditional quantile, and keeps both inside the interval and finite, which is what the safe range is for.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Fit a joint distribution from data, then sample and evaluate it (Priority: P1)

A decision analyst has a table of n observations of d related uncertain quantities, such as project cost, schedule length and a market share. Today they can fit a metalog to each column, but sampling those metalogs separately treats the quantities as independent. With this feature they fit one joint model in a single step:
- each column gets its own metalog marginal, with its own bounds, number of terms and fit method;
- the dependence between columns comes from the empirical beta copula, which assumes no particular dependence shape.

They then draw correlated joint scenarios and evaluate the joint density, log density and cumulative probability at any point.

**Why this priority**: This is the core value: correlated scenarios from trusted marginals. Every other story builds on a fitted joint model.

**Independent Test**: Fit a joint model to a sample with known dependence, such as a sample drawn from a known joint distribution. Check three things: joint samples reproduce the sample's rank dependence within sampling error; each column of the joint samples follows its fitted marginal; and densities and probabilities agree with an independent reference computation of the same model.

**Acceptance Scenarios**:

1. **Given** an n×d sample with d ≥ 2 and one set of marginal settings, **When** the analyst fits a joint model, **Then** every column is fitted with those settings, and the model holds d marginals and the copula.
2. **Given** an n×d sample and a separate marginal setting per column (for example, cost bounded below by 0, a share bounded in [0, 1], and an unbounded return), **When** the analyst fits a joint model, **Then** each column's marginal uses its own setting.
3. **Given** an n×d sample, a metalog already fitted to a long single-variable history for one column, and settings for the others, **When** the analyst fits a joint model, **Then** that column uses the supplied metalog unchanged, the other columns are fitted from the joint data, and the dependence comes from the joint data's ranks.
4. **Given** a fitted joint model, **When** the analyst draws N joint samples, **Then** they get N rows of d values, every value lies inside its marginal's support, and the samples' rank correlations match the data's within sampling error.
5. **Given** a fitted joint model and a point inside the joint support, **When** the analyst evaluates the joint density and log density, **Then** the density is strictly positive and the log density is finite.
6. **Given** a fitted joint model, **When** the analyst evaluates the joint cumulative probability at a point, **Then** the result is between 0 and 1 and doesn't decrease as any coordinate grows.
7. **Given** a fitted joint model, **When** a researcher evaluates the copula alone on uniform-scale inputs, **Then** the copula density integrates to 1, and for data without ties each one-dimensional margin of the copula is uniform. With ties the model is the average-rank empirical beta copula, whose margins are close to uniform but not exactly uniform.
8. **Given** the same sample with one column's values tied, **When** the analyst fits twice, **Then** both fits are identical: fitting is deterministic and needs no random seed.

---

### User Story 2 - Save and reload a joint model (Priority: P2)

An analyst fits a joint model and wants to archive it, share it with a colleague, or reload it in a later session. The saved file must not contain their raw data.

**Why this priority**: Models that can't be saved can't be shared or audited. That matters to decision analysts as soon as there's a working model (P1).

**Independent Test**: Save a fitted model, reload it, and check that every output (samples with the same seed, densities, probabilities) is identical. Check that the file contains no raw data values.

**Acceptance Scenarios**:

1. **Given** a fitted joint model, **When** it's saved and reloaded, **Then** the reloaded model gives identical outputs for identical inputs and seeds.
2. **Given** a saved empirical beta model, **When** the file is inspected, **Then** it contains ranks and fitted marginals but none of the original data values.
3. **Given** a saved joint model, **When** its marginals are read, **Then** each is stored in the existing single-variable metalog file format.
4. **Given** a file saved by this release, **When** a later release changes internal tuning constants, **Then** the file still loads and gives the same outputs, within the documented tolerances. A later release is a different library version, so the bit-for-bit scope of FR-007 doesn't apply.

---

### User Story 3 - Condition on a scenario and query it (Priority: P3)

An analyst wants to ask "given that the schedule is 14 months, what is the 90th percentile of cost?" or "given that cost exceeds its 90th percentile, how is the schedule distributed?". They condition the joint model on any mix of:
- exact values ("schedule = 14");
- intervals ("cost > a", "cost ≤ b", "a < share ≤ b");
- unconstrained variables.

They then sample the scenario, evaluate its density, and read each non-exact variable's conditional cumulative probability and quantiles. They can query the scenario repeatedly, and save it.

**Why this priority**: Conditional questions are how analysts use a joint model in decisions and stress tests. This needs P1 in place, but on top of P1 it's independently valuable.

**Independent Test**: Condition a fitted model on exact values and intervals. Check that:
- conditional samples respect every condition;
- conditional densities, probabilities and quantiles match an independent reference computation;
- a reloaded scenario gives identical results.

**Acceptance Scenarios**:

1. **Given** a fitted model and an exact condition on one variable, **When** the analyst draws conditional samples, **Then** that variable's column repeats the given value in every row, and every other column varies.
2. **Given** a fitted model and an interval condition "cost > a", **When** the analyst draws conditional samples, **Then** every sampled cost is above a, and cost still varies within the interval.
3. **Given** a mixed condition (one exact, one interval, the rest unconstrained), **When** the analyst requests a non-exact variable's 90th conditional percentile, **Then** the value matches an independent reference to within a relative error of 1e-8, and its conditional cumulative probability there is 0.9 to within 1e-10. These tolerances hold whenever the probability of the interval conditions together is at least 1e-12 (FR-023).
4. **Given** two different conditioning patterns on the same model, **When** both are evaluated, **Then** neither requires the model to be prepared again for the new pattern.
5. **Given** a conditioned scenario, **When** it's saved and reloaded, **Then** it gives identical results.
6. **Given** a condition with a value outside a variable's possible range, **When** the analyst conditions, **Then** they get a clear error naming the problem, not an invalid result.

---

### User Story 4 - Model joint extremes with a Student-t copula (Priority: P4)

A risk-focused analyst worries that large losses in different lines happen together more often than the data alone can show. They choose the Student-t family when fitting. Its correlation comes from the data's rank dependence. Its tail heaviness ν is either fixed by the analyst or chosen from the data. The model records which way ν was set, and whether the estimated correlation had to be repaired to be valid. They sample, evaluate (including joint cumulative probabilities) and condition on exact values as in P1–P3.

**Why this priority**: It serves a specific, important audience (tail risk), but the P1–P3 workflow is already complete without it.

**Independent Test**: Fit the t family to samples from a known t joint distribution. Check that:
- the estimated correlation and ν approach the true values as n grows;
- densities and exact-condition results match an independent reference implementation;
- the model's rank correlation and tail-dependence coefficient match their closed forms.

**Acceptance Scenarios**:

1. **Given** a sample and the t family with no ν given, **When** the analyst fits, **Then** ν is chosen from a documented candidate set by likelihood, and the model records that ν was estimated.
2. **Given** a sample and the t family with ν = 4, **When** the analyst fits, **Then** the model uses ν = 4 and records that it was fixed.
3. **Given** data whose estimated correlation matrix isn't valid, **When** the analyst fits the t family, **Then** the matrix is repaired to the nearest valid correlation matrix, and the model reports that it was repaired.
4. **Given** a t model, **When** the analyst conditions on exact values, **Then** conditional results are exact and match the reference.
5. **Given** a t model with 2 ≤ d ≤ 20, **When** the analyst evaluates the joint cumulative probability at a point, **Then** it matches an independent reference to an absolute error of 1e-4, and repeated evaluations give identical results.
6. **Given** a t model, **When** the analyst requests the joint cumulative probability with its error estimate, **Then** they get the same probability as the ordinary request, plus an error estimate, and the reference value lies within that estimate's stated bound.
7. **Given** a t model, **When** the analyst conditions on an interval, **Then** they get a clear, documented error saying interval conditioning is available for the empirical beta family only.

---

### User Story 5 - Reproducible scenarios with the HDR generator (Priority: P5)

An analyst whose organization shares scenario libraries wants joint samples that can be reproduced from counter-based stream IDs (the HDR generator), as well as from the standard JAX random keys. They give each variable a stable integer ID when fitting, and one HDR parameter set when sampling. Each variable's stream is keyed by its own ID, so adding, removing or reordering other variables never changes its uniform draws, and the ID is the same whichever copula family is fitted.

**Why this priority**: Reproducibility across tools matters to a subset of users. Sampling already works with JAX keys (P1).

**Independent Test**: Sample the same model with the HDR generator twice and check the results are identical. Check that each variable's stream is keyed by its ID, and that HDR and JAX-key sampling give identical samples when fed identical uniform draws.

**Acceptance Scenarios**:

1. **Given** a model fitted with variable IDs (101, 205, 330), **When** the analyst samples with HDR parameters, **Then** each variable's stream uses its own ID as the HDR variable coordinate, and the empirical beta family's internal row choice uses the model's row stream ID.
2. **Given** a model with variables (cost: 101, schedule: 205), **When** a third variable with ID 330 is added and the model is refitted on the same rows, **Then** cost's and schedule's uniform streams are unchanged. The guarantee is on the uniform streams, not on the samples: the samples can still change, because the dependence was refitted, and because the empirical beta's default row stream ID moves when a higher ID is added (FR-018).
3. **Given** the same HDR parameters, **When** the analyst samples twice, **Then** the samples are identical.
4. **Given** an empirical beta model and a t model of the same dimension, **When** both are sampled with the same HDR parameters, **Then** each variable draws from the stream keyed by its ID in both.
5. **Given** a fitted model, **When** the same data is refitted with its variables in a different order (same IDs, same row stream ID, nothing added or removed) and sampled with the same HDR parameters or JAX key, **Then** each variable's uniform stream is unchanged for both families. For the empirical beta family each variable's samples are also identical, so the sample table is the same with its columns reordered. For the Student-t family the samples can change, because its sampling construction depends on variable order. This sample guarantee is for the joint model's sampling: for a conditioned scenario only the uniform streams are guaranteed (FR-018).

---

### User Story 6 - Fit many datasets at once (Priority: P6)

A Monte Carlo researcher has B datasets of the same shape, for example bootstrap resamples or simulation replicates. They fit all B joint models in one batched call, and fitting new datasets whose row counts fall inside an already-seen size band doesn't pay the preparation cost of the copula's own computations again. Each column's marginal fit prepares as the existing single-variable fit does (FR-012).

**Why this priority**: Batched throughput is why the library exists, but single-dataset use (P1) already delivers value.

**Independent Test**: Fit B datasets in one batch and check that each result matches fitting that dataset alone: identical copula parameters, and marginals within the solver's tolerance. Fit datasets with different row counts inside one size band and check that the second fit takes no new preparation step for the copula's own computations.

**Acceptance Scenarios**:

1. **Given** B datasets sharing n and d, **When** the researcher fits them as a batch, **Then** each batched result has the same ranks, correlation and ν as the individually fitted result, and marginal coefficients that agree to within 1e-7 of the largest coefficient.
2. **Given** a model already fitted at n = 1,000, **When** a dataset with n = 1,010 is fitted, **Then** the copula's own computations need no new preparation step, because both fall inside the same power-of-two size band. Each column's marginal fit prepares as the existing single-variable fit does, and so do the short steps that read the unpadded data before it is padded (FR-012, SC-007).

---

### Edge Cases

- **Non-finite values** (NaN or infinity) in the data: fitting is rejected with a clear error.
- **Data with only one column:** rejected. A joint model needs at least two variables.
- **Too few rows for a requested marginal fit** (fewer rows than that column's number of terms): rejected with a clear error naming the column.
- **Data outside a supplied pre-fitted marginal's support** (for example, a negative value against a marginal bounded below by 0): rejected with a clear error naming the column.
- **One bad dataset in a batch** (a non-finite value, a constant column, data outside a supplied marginal's support, or a marginal that isn't valid): the whole batched fit is rejected with the error that dataset gives alone. No partly valid batch is returned.
- **Heavy ties** in a column (rounded or discrete data): handled with average ranks, deterministically.
- **A constant column** (every row has the same value): rejected for both families with a clear error naming the column, even when that column's marginal is supplied already fitted. Its ranks carry no dependence information, and the Student-t family's Kendall's tau is undefined.
- **An interval condition with lower ≥ upper, or entirely outside the variable's possible range:** rejected with a clear error.
- **An exact-value condition exactly on a variable's bound** (for example "cost = 0" on a cost bounded below by 0): rejected with the same clear error as a value outside the range, because the support is the open interval. A bound is still valid as the end of an interval ("cost > 0").
- **An interval condition that partly overlaps the variable's possible range** (for example "share > −0.2" on a share bounded in [0, 1]): clipped to the range silently, since it describes the same event. The scenario stores the bounds as given.
- **Every variable conditioned on an exact value:** allowed. Samples repeat the given values, each variable's CDF is a step at its value and its quantile is the value, and the log density over zero free variables is 0.
- **Interval conditions with effectively no probability under the model:** rejected when the probability of all interval conditions together, given any exact-value conditions, is below 1e-300, rather than returning a degenerate or invalid result. Exact-value conditions inside the support are never rejected, however far in the tail, because their weights are renormalized.
- **Evaluating at extreme probabilities near 0 or 1:** values are kept inside a documented safe range, so samples and quantiles are always finite.
- **Very large data and many query points:** evaluation uses bounded memory. Data beyond the performance target (n > 100,000 or d > 20) still works, and the docs say it's slower. No time limit or scaling is promised there.
- **The t family with an estimated correlation matrix that isn't valid:** repaired, and the repair is reported.
- **The t family with an interval condition:** a clear, documented error.
- **The joint cumulative probability on a t model in high dimensions:** computed by numerical integration, so it's accurate to an absolute error of 1e-4 for d ≤ 20 rather than exact. Above d = 20 the accuracy is best-effort, and the error-estimate operation (FR-024a) reports it. It's deterministic for identical inputs in every dimension (FR-024).

## Requirements *(mandatory)*

### Functional Requirements

#### Fitting

- **FR-001**: Users MUST be able to fit a joint model from an n×d data sample with d ≥ 2 in one call.
- **FR-002**: Each column's marginal MUST be fitted by the library's existing single-variable metalog fitting, without separate copula-specific marginal logic.
- **FR-003**: Users MUST be able to give one marginal setting for all columns, or a separate entry per column. Each per-column entry is either fit settings (full-metalog settings with bounds type, bound values, number of terms and fit method, or three-quantile settings), which are fitted from that column's data, or an already-fitted metalog, used unchanged. The copula's ranks always come from the joint data.
- **FR-004**: Marginal settings MUST default to the library's always-valid (Feasible) fit method and default term order.
- **FR-005**: Every metalog type the library produces, including the three-quantile type, MUST be accepted as a marginal of a joint model, whether it's fitted from the joint data or supplied already fitted.
- **FR-006**: The copula family MUST be an explicit choice between the empirical beta copula (the default) and the Student-t copula. The choice MUST be recorded on the model and saved with it.
- **FR-007**: Fitting MUST be deterministic for identical data and settings: repeated fits MUST be bit-for-bit equal on the same backend (CPU or GPU), platform and library versions. This is what "identical", "deterministic" and "exactly" mean throughout this spec. Across backends or library versions, results MUST agree only within the documented numerical tolerances. Ties MUST be resolved by average ranks.
- **FR-008**: For the t family, users MUST be able to fix ν. When they don't, ν MUST be chosen by likelihood from a documented, fixed candidate set. The model MUST record which way ν was set.
- **FR-009**: For the t family, correlation MUST be estimated from the exact Kendall's tau-b (not a subsample), computed in O(n log n) time per pair of variables (Knight 1966), so fitting stays deterministic and matches the standard reference. An estimate that isn't a valid correlation matrix MUST be repaired to the nearest valid one, and the model MUST record that the repair happened.
- **FR-010**: Fitting MUST reject non-finite values, d < 2, row counts too small for the requested marginal fits, a constant column (every row has the same value, for either family, with the error naming the column), and data falling outside a supplied pre-fitted marginal's support, each with a clear error.
- **FR-011**: Users MUST be able to fit B datasets that share n and d in one batched call, and each result MUST match fitting that dataset alone: copula parameters (ranks, correlation, ν) identical, marginal coefficients within 1e-7 of the largest coefficient (the existing Feasible solver's tolerance across batch sizes), and outputs within the tolerance that follows from it. A batched fit is all or nothing: if any dataset in the batch fails a check that FR-010 names, or gives a marginal that isn't valid, the call MUST fail with the error that fitting that dataset alone gives, and MUST NOT return a partly valid batch.
- **FR-012**: Datasets whose row counts fall in the same power-of-two band MUST NOT require new model preparation (compilation). Each column's marginal fit follows the existing single-variable fit's compilation behavior: its quantile step compiles once for each distinct row count, so a new row count inside a band does compile that step. So do the short steps that read the unpadded data before it is padded (the checks that the data are finite and that no column is constant, the column slices, a supplied marginal's support check, and the padding itself), and none of the copula's own computations. This is an exception to the constitution's rule that the data can't extend the set of compiled shapes, and the plan records and justifies it (plan.md, Complexity Tracking). Sizes and choices the caller makes MAY trigger compilation, as in the existing library: the number of query points, the sample size, the batch size B, the number K of conditions in a batch of conditions, the dimension d, the copula family, the random source (a JAX random key or the HDR generator), the number of seeds or HDR coordinates in a batched sampling call, each column's marginal entry kind (full-metalog settings, three-quantile settings or an already-fitted metalog), each marginal's bounds type, number of terms, fit method and term order, an input array's dtype or weak type (for example, condition modes given as 32-bit integers instead of the default 64-bit ones), and whether ν or the row stream ID is given. Whether ν is given also sets the model's record of whether ν was fixed or estimated, and that record selects the compiled code, so a model fitted with ν given and one fitted without it compile their methods separately. The documentation MUST say which inputs do. "Bounded" compilation is measured against the data: for one set of those caller choices, the copula's own computations compile at most once per power-of-two band of n, and never again for new data values, variable IDs, seeds, conditioning patterns, or condition values and bounds. This follows Principle IV of the constitution (version 1.0.1), which says its "fixed, documented set that the data cannot extend" limits sizes that come from the data, and that sizes and choices the caller makes may compile anew, with the documentation saying which arguments do.

#### Evaluating and sampling

- **FR-013**: Users MUST be able to evaluate the joint density, log density and cumulative probability at any point. The copula-scale density, log density and cumulative probability MUST also be available on uniform-scale inputs. (For the t family's cumulative probabilities, see FR-024.)
- **FR-014**: Inside the joint support, densities MUST be strictly positive and log densities finite. For a conditioned scenario, the support is the conditioned support (FR-021).
- **FR-015**: Evaluating many points against a large fitted model, or against a conditioned scenario, MUST use working memory that doesn't grow with the number of points. For densities and log densities it MUST NOT grow with the number of rows either. For cumulative probabilities and conditional quantiles of the empirical beta family it MAY grow with the square root of the number of rows (the window of ranks one evaluation reads), and no faster. Only the model or scenario itself (proportional to rows × variables) and the inputs and results (proportional to points × variables) may grow in proportion to them.
- **FR-016**: Users MUST be able to draw joint samples, and copula-scale (uniform) samples, of any requested size, using either a standard JAX random key or the HDR generator. Sampling MUST be batchable over seeds and over the HDR coordinates, and each batched result MUST be identical to sampling with that seed alone.
- **FR-017**: For identical underlying uniform draws, both random sources MUST produce identical samples: bit-for-bit equal, in the scope FR-007 defines.
- **FR-018**: Fitting MUST require a stable integer ID for each variable (distinct, non-negative), given as any length-d sequence of integers (a list, tuple or integer array), stored on the model as an integer array and saved with it. Each variable's uniform stream MUST be keyed by its ID (the HDR variable coordinate, or a JAX key folded with the ID), never by its position. With the HDR generator, draw i MUST use trial index `trial + i`. The empirical beta row choice MUST use a stored row stream ID that defaults to one more than the largest variable ID. The row stream ID MUST be a non-negative integer too. A row stream ID that is negative or equal to any variable ID, and variable IDs that are negative or not distinct, MUST be rejected with a clear error (a `ValueError`), both when fitting and when loading a saved model. Because the default row stream ID follows the largest variable ID, adding a variable with a higher ID moves it, which changes the empirical beta's row choices and therefore its samples. A user who needs the row choices to stay fixed MUST be able to pass the row stream ID explicitly. When variables are only reordered (same data, same IDs, same row stream ID, nothing added or removed), each variable's uniform stream MUST be unchanged for both families. For the empirical beta family each variable's samples from the joint model (joint and copula-scale sampling) MUST also be identical, so the samples are the same with their columns reordered. For the Student-t family the samples MAY change, because its sampling construction depends on variable order, and the documentation MUST say so. For a conditioned scenario of either family, only the uniform streams are guaranteed under reordering: conditional samples MAY change, because the scenario's row weights are summed in column order and a rounding difference can move a row choice, and the documentation MUST say so.
- **FR-019**: Uniform draws MUST be kept inside a documented safe range before conversion, so no sample is infinite. For an interval variable of a conditioned scenario, the safe range MUST be widened to include its interval, so samples and quantiles stay inside the interval as well as finite.

#### Conditioning

- **FR-020**: Users MUST be able to condition a joint model with a per-variable mode: unconstrained, exact value, or interval. Intervals cover "≤ a", "> a" and "a < X ≤ b". Modes can be mixed across variables. Values and bounds are given on each variable's original scale. Conditions on the copula (uniform) scale aren't supported in v1.
- **FR-021**: A conditioned scenario MUST support sampling, density and log density, and each variable's conditional cumulative probability and quantiles. For an exact-value variable, the CDF MUST be a step at its value and the quantile MUST be the value. When every variable is exact-valued, the scenario MUST be allowed, and its log density (over zero free variables) MUST be 0. Conditional samples MUST always have d columns, with exact-value variables repeating their given value, and interval variables sampled inside their interval. Conditional sampling MUST use the same streams as FR-018: each non-exact variable draws from the stream keyed by its ID, the empirical beta row choice draws from the row stream, and an exact-value variable draws nothing from its stream. The conditioned support is the set of points where every non-exact variable lies inside its marginal's support and inside its interval, if it has one. FR-014 applies inside the conditioned support, and outside it the density MUST be 0 and the log density −∞. When every variable is unconstrained, the scenario MUST equal the unconditional model within the documented tolerances: its density and log density equal the joint model's, and each variable's conditional CDF and quantile equal its marginal's. For the empirical beta family, an interval from −∞ to +∞ MUST be allowed, MUST give the same results as an unconstrained variable, and MUST be stored as given. For the Student-t family every interval condition is rejected, this one included (FR-023).
- **FR-022**: Changing the conditioning pattern MUST NOT require new model preparation. Conditioning patterns MUST be batchable: one model MUST accept a batch of conditions, and a batched model of B fits MUST accept either one condition shared by all B or B conditions, one per fit. Each batched result MUST match conditioning that model on that condition alone.
- **FR-023**: For the empirical beta family, conditioning MUST be exact for every mode, meaning it's computed from the model's closed form, with no sampling or approximation error beyond floating point. Conditional quantiles at probabilities from 0.001 to 0.999 MUST be within a relative error of 1e-8 of an independent reference, and conditional cumulative probabilities within 1e-10, whenever the probability of all interval conditions together, given any exact-value conditions, is at least 1e-12. That range of probabilities is sized to keep the quantile inside the safe range of FR-019 at the smallest covered interval probability (1e-12 × 0.001 = 1e-15, above the safe range's edge of about 1.1e-16). For a probability outside 0.001 to 0.999 the quantile MUST stay valid (finite, inside its interval, and non-decreasing in the probability): it's kept inside the safe range of FR-019, which includes the interval, its accuracy is best-effort, and the documentation MUST say so. Below an interval probability of 1e-12, down to the 1e-300 rejection limit (FR-025), results MUST stay valid (samples inside every interval, finite densities, cumulative probabilities between 0 and 1 and non-decreasing), but accuracy is best-effort, and the documentation MUST say so. For the t family, exact-value conditioning MUST be exact, and interval conditioning MUST fail with a clear, documented error.
- **FR-024**: For the t family, the joint and copula-scale cumulative probabilities MUST be available in v1, for every d ≥ 2, by evaluating the multivariate t cumulative distribution (Genz & Bretz 2009). Results MUST be deterministic for identical inputs in every dimension, using one fixed integration lattice size: a point evaluated alone and the same point evaluated inside a batch MUST give identical results. For 2 ≤ d ≤ 20 they MUST be within an absolute error of 1e-4 of an independent reference. For d > 20 the result MUST still be returned, but its accuracy is best-effort: the documentation MUST say so, and MUST point users to the error estimate (FR-024a).
- **FR-024a**: For the t family, a separate operation MUST return each joint or copula-scale cumulative probability together with its integration error estimate. The ordinary cumulative probability MUST return probabilities only, consistent with every other distribution in the library.
- **FR-025**: A variable's possible range (its support) is open at each finite bound. Conditions with an exact value outside the range or exactly on a bound, an empty interval, an interval outside the range, or (for the empirical beta family) interval conditions whose joint probability, given any exact-value conditions, is below 1e-300 MUST be rejected with a clear error. So MUST a mode that isn't one of the three (unconstrained, exact value, interval), and modes, values or bounds that don't give one entry for each variable. Exact-value conditions inside the support MUST NOT be rejected for being in a tail. An interval that partly overlaps the range MUST be clipped to it, not rejected, and the stored scenario MUST keep the bounds as given. A rejected condition MUST never return a result: it raises an ordinary exception when the call is made directly, and surfaces through JAX's checked-error mechanism (checkify) when the call runs under JAX's jit or vmap transforms.

#### Persistence and integration

- **FR-026**: Joint models and conditioned scenarios MUST save to and load from JSON, with identical outputs after reloading. Loading MUST validate a model's variable IDs and row stream ID (FR-018) and a scenario's conditions (FR-025) again, by the same rules, and MUST reject a file that fails with the same clear error. Loading MUST also validate an empirical beta model's saved ranks: n rows of d finite values, each a multiple of ½ from 1 to n, with each column summing to n(n + 1)/2, as average ranks do. A file whose ranks fail MUST be rejected with a clear error (a `ValueError`), never loaded as an invalid model.
- **FR-027**: Saved joint models MUST store each marginal in the existing single-variable metalog format, and MUST NOT store the raw data values.
- **FR-028**: Saved files MUST NOT depend on internal tuning constants, so later tuning changes can't break them. The 1e-300 rejection limit (FR-025) is documented behavior, not an internal tuning constant: a scenario this release saves MUST still load in later releases, so the limit can't be raised without a breaking change. The same holds for the eigenvalue floor (1e-10) that a Student-t correlation matrix is checked against when fitting and again when loading (FR-009, FR-026): it's documented behavior, a model this release saves MUST still load in later releases, and so the floor can't be raised without a breaking change.
- **FR-029**: Loading the existing library MUST NOT load the copula feature, and no existing public name, default, accepted input or saved format may change.
- **FR-030**: The feature MUST ship with a user-guide notebook, a matching interactive example app, API reference entries and a README section, and MUST be released as a minor version (3.1.0).

### Key Entities

- **Joint model:** a multivariate distribution made of d fitted metalog marginals (one per variable, each with its own settings) and a copula of one family. It can be sampled, evaluated, conditioned and saved.
- **Empirical beta copula:** non-parametric dependence defined by the sample's ranks (n×d, average ranks for ties). It has no parameters to estimate, and it represents the observed dependence without assuming a shape.
- **Student-t copula:** parametric dependence defined by a d×d correlation matrix and the tail heaviness ν. It records whether ν was fixed or estimated, and whether the correlation was repaired.
- **Conditioned scenario:** a joint model plus a per-variable conditioning mode and values or bounds. It's queried repeatedly, and it can be saved.
- **Marginal entry:** per column, either the existing single-variable fit settings (full-metalog or three-quantile: bounds type and values, number of terms, fit method, term order), or an already-fitted metalog. Given once for all columns, or once per column.
- **Variable ID:** a stable, user-assigned integer per variable. It keys that variable's random stream for both generators, and it travels with the model when saved. "Stable" means the user keeps one ID for one real-world variable across refits, models and files, and the library never assigns, derives or changes an ID. Two models give a variable the same uniform stream exactly when they give it the same ID. The empirical beta model also stores a row stream ID.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: An analyst can go from a data table to correlated joint scenarios in a single fitting step, plus a single sampling step.
- **SC-002**: Every density, probability, conditional quantile and estimated parameter agrees with an independent reference computation within documented tolerances, across every combination of the two families, four marginal bounds types, and the three conditioning modes where they're supported.
- **SC-003**: The copula density integrates to 1, and for data without ties the copula margins are uniform, within documented tolerances. With ties the empirical beta model uses average ranks, so its margins are not exactly uniform; its density still integrates to 1 and its CDF is still a valid CDF.
- **SC-004**: 100% of conditional samples satisfy their conditions, and 100% of samples lie inside their marginals' supports.
- **SC-005**: Saving and reloading reproduces 100% of outputs exactly (bit-for-bit on the same backend, platform and library versions, as FR-007 defines), and no saved file contains raw data values.
- **SC-006**: Batched fitting of B datasets gives copula parameters identical to fitting each alone, and marginal coefficients within 1e-7 of the largest coefficient.
- **SC-007**: Fitting a new dataset whose row count falls in an already-seen power-of-two band triggers no new preparation of the copula's own computations. Each column's marginal fit behaves as the existing single-variable fit does, and the short steps that read the unpadded data before it is padded prepare anew (FR-012).
- **SC-008**: Existing single-variable workflows show no slowdown on the project's CPU benchmark, meaning no existing measurement's time on the branch exceeds its time on `development` by more than 5% on the same machine. The comparison is measurement by measurement: the same benchmark phase, fit method and sizes, for every measurement both runs reached, on the fastest timed run. A measurement over 5% is run again, and counts as a slowdown only if the second run is over too. The benchmark gives each phase a share of a time budget, so an existing phase that reaches fewer sizes on the branch, because the copula phase takes a share, isn't a slowdown. None of the existing workflows' public names, defaults or file formats change.
- **SC-009**: The feature meets the project's 95% branch-coverage and 95% documentation-coverage thresholds on its own.
- **SC-010**: A new user can follow the user-guide notebook end to end, from fitting through sampling, conditioning and saving, with every cell running as published.
- **SC-011**: With up to 100,000 rows and 20 variables, on the project's reference laptop (an Apple M3 with 8 cores and 8 GB, as the CPU benchmark results record) or a comparable machine, measured by the copula phase of the project's CPU benchmark as the fastest of up to 3 timed runs after a first run that prepares the computation (the first run's preparation time is reported but not limited), each of these completes within 10 seconds for either family: fitting one dataset (B = 1); drawing 10,000 joint samples; evaluating 10,000 joint densities; conditioning a fitted model (setup); drawing 10,000 conditional samples; evaluating conditional quantiles for 1,000 rows of probabilities, one quantile for each variable in every row (1,000 × d quantiles, so 20,000 at d = 20). Evaluating the joint CDF at 1,000 points also completes within 10 seconds for either family, at the 1e-4 accuracy target for the Student-t family. These targets are for one dataset on CPU. Batched fitting (B > 1) and GPU performance have no target in v1: they MUST work, and their timings are reported but not limited. A line the benchmark skipped or cut short for lack of time budget counts as not measured, not as met: the run is repeated with a larger budget until every line is measured.

## Assumptions

- **Data only:** users start from multivariate data. Building a joint model from expert-elicited correlations (and the Gaussian copula that would serve it) is out of scope for this release.
- **Families:** only the empirical beta and Student-t families are included. Archimedean families, vines, the raw empirical copula and the checkerboard copula are out of scope.
- **Batches:** datasets in one batch share n and d. Ragged batches and missing values are out of scope.
- **Conditioning outputs:** conditional moments (mean, variance) aren't provided. Users can average conditional samples.
- **Term counts:** the number of terms per column is chosen by the user. Automatic selection per column waits for the separate selection-criteria work.
- **Multivariate t CDF:** the t family's joint cumulative probability uses Genz–Bretz numerical integration, built in the library with a fixed, deterministic integration rule and documented accuracy. It adds one more pull request to the delivery series.
- **Performance target:** n ≤ 100,000 and d ≤ 20 is the design scale (SC-011). The t correlation uses Knight's O(n log n) tau-b. The t CDF's fixed lattice is sized to hold 1e-4 up to d = 20, and accuracy above that is best-effort (FR-024). Beyond the design scale everything still works, with no time limit or scaling promised.
- **Delivery:** the feature arrives in a series of pull requests and stays non-public until the final one: nothing is exported, and there's no user guide or README section. The final pull request exports the API, publishes the user guide and bumps the version. Each module's API reference entry arrives with the module, because the constitution asks for one whenever a module is added.
- **Tolerances:** "within the documented tolerances" (FR-007, FR-021, SC-002, SC-003) means the table in contracts/python-api.md § Tolerances, which gives a number for each kind of result. The numbers this spec states itself (FR-011, FR-023, FR-024) are repeated there.
- **Governing rules:** the project constitution governs: float64 throughout, independent references for every numerical result, documented tuning constants, bounded compilation, and reproducible randomness.
- **Earlier design notes:** SPEC_COPULA.md and ISSUE_COPULA.md at the repository root record the 2026-12-09 design this spec started from. This spec and its design documents (plan.md, research.md, data-model.md and the contracts) supersede them wherever they differ. For example, both still describe random streams keyed by position (`variable + j`), which FR-018 replaced with variable IDs.
