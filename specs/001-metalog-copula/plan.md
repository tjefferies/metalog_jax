# Implementation Plan: Copulas with Metalog Marginals

**Branch**: `001-metalog-copula` (delivered as `feature/copula-*` branches, one per PR) | **Date**: 2026-12-09, revised 2026-12-10 and 2026-12-13 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-metalog-copula/spec.md`

## Summary

Add `metalog_jax.copula`, a subpackage that fits a joint distribution from an n×d sample: one metalog marginal per column, and a copula from one of two families.

- **Empirical beta copula** (Segers, Sibuya & Tsukahara 2017): non-parametric, built from average ranks padded to a power of two.
- **Student-t copula** (Demarta & McNeil 2005): ρ from exact Kendall's tau-b (Knight's O(n log n) algorithm), and ν either fixed or chosen by profile likelihood over a fixed grid.

Joint models sample (jax.random or HDR), evaluate densities and CDFs, and condition with per-variable `FREE`/`EQUAL`/`INTERVAL` modes (Student-t: `FREE`/`EQUAL` only). They save to JSON, and every result is checked against an independent reference.

The technical approach (see [research.md](research.md)):
- **Empirical beta densities:** a matrix multiply plus a logsumexp, streamed in tiles.
- **Empirical beta CDFs, interval masses and conditional quantiles:** a recurrence along the lattice of ranks, evaluated on a fixed window, in place of one incomplete-beta call per row (R21).
- **Tails:** the marginals and the copula exchange logits, not probabilities, so conditions deep in the upper tail keep their accuracy (R20).
- **Special functions:** the ones JAX lacks are implemented once, privately: inverse incomplete beta and gamma, and the t CDF and quantile.
- **Student-t joint CDF:** Genz–Bretz integration on a fixed randomized lattice, with a deterministic error estimate.
- **Random streams:** keyed by stable, user-assigned variable IDs (constitution Principle V).

### What changed on 2026-12-10

The spec's second and third clarification sessions (both on 2026-12-10) added requirements, and this revision brings the plan and its design documents into line. The last three rows come from the third session.

| Spec change | Plan response |
|---|---|
| "Identical" means bit-for-bit on one backend, platform and set of library versions (FR-007) | R22: where bit equality is promised, fixed-size tiles for every sum that a promise covers, and samplers that sample each member of a caller's `jax.vmap` batch alone (`_each_member_alone`), because fixed tiles alone don't keep that batch bit-equal. Inside a derivative, a batch's samples agree with its members sampled alone within rounding only |
| SC-011 limits seven operations, with a stated protocol and reference laptop | R18: the benchmark phase covers all seven. Measured costs showed the earlier design missed two of them by orders of magnitude, hence R21 |
| Conditional accuracy must hold down to an interval probability of 1e-12 (FR-023) | R20: logit-scale exchange with the marginals, which adds two private methods to `MetalogBase` |
| An exact value on a bound is rejected (FR-025) | R7: the check is on the value scale, against the bounds |
| The t CDF's 1e-4 is promised for d ≤ 20 only (FR-024) | R12, and the `cdf` contract |
| Reordering variables: empirical beta samples unchanged, Student-t samples may change (FR-018) | R14: per-column marginal fits and a row choice with no sum over variables |
| Batches of conditions (FR-022), sampling batched over seeds (FR-016) | R7, R16, and the `condition` contract |
| IDs and conditions are validated again at load (FR-026) | R14, R15, and the JSON contract |
| A constant column is rejected for both families (FR-010, third clarification session) | R13: a max == min value check through `assert_condition`, before the ranks and tau-b. The `fit_copula` Raises table, the data model's invariants and R19's tests |
| The empirical beta sample guarantee under reordering covers the joint model only; a conditioned scenario guarantees its streams (FR-018) | No design change: R14 and the sampling contract already said so, and now cite the spec |
| A negative row stream ID is rejected, at fit and at load (FR-018, FR-026) | No design change: the contracts and data model already rejected it. R14's shared check and R19's load test now name it |

A second consistency analysis the same day changed no algorithm. It moved each module's `automodule` entry into the PR that creates the module (Principle VII), named every benchmark harness file the copula phase touches (R18), ran the Student-t evaluators through query tiles (FR-015, R16), added load-time checks of the saved ranks and of the mode values (FR-026, R15), and made SC-008 a comparison of measurements.

A revision on 2026-12-13 changed no design, and brought the documents into line with the code. Spec FR-012 now also lists the number of seeds or HDR coordinates in a batched sampling call, an input array's dtype or weak type, and the static `df_method` that giving `df` sets. The R22 row above now names the per-member sampling under a caller's `jax.vmap`, and the sampling contract and quickstart §7 promise that batch bit-equal outside a derivative only.

## Technical Context

**Language/Version**: Python ≥ 3.11 (CI matrix 3.11–3.14), float64 throughout (`jax_enable_x64`, enabled by `metalog_jax/__init__.py`)

**Primary Dependencies**: jax ≥ 0.8.0, chex, flax (`struct.dataclass`), plotly. No new runtime dependency. scipy (≥ 1.16.3) and hypothesis are test-only references.

**Storage**: JSON through `dumps`/`loads` and `save`/`load`. Marginals are embedded in the existing metalog JSON format.

**Testing**: pytest with absltest/parameterized test classes, Hypothesis (`ci`/`dev`/`nightly` profiles), doctests, and coverage ≥ 95% branch and docstring for `metalog_jax/copula` on its own. Commands: `make test`, `make quality-gate`, `make ci`.

**Target Platform**: CPU (laptop and server) and CUDA 12 GPUs through `jax[cuda12]`. SC-011 is measured on the reference laptop CPU (Apple M3, 8 cores, 8 GB) or a comparable machine. GPU runs have no time limit in v1.

**Project Type**: Python library (a new subpackage of `metalog_jax`)

**Performance Goals** (SC-011): at n ≤ 100,000 and d ≤ 20, for one dataset (B = 1) and either family, each of these takes ≤ 10 s:
- the fit;
- 10,000 joint samples;
- 10,000 joint densities;
- conditioning a fitted model (setup);
- 10,000 conditional samples;
- 1,000 conditional quantiles, measured as `ppf` on a (1,000, d) array;
- the joint CDF at 1,000 points, at 1e-4 absolute error for the Student-t family.

The time is the fastest of up to 3 runs after a first run that compiles, which is how the benchmark harness already measures. Batched fits (B > 1), GPU runs, and data beyond the design scale work and are reported, with no limit.

**Performance risks**, with measurements and mitigations in research.md R18:
- the empirical beta conditional quantiles (R7): about 13 s estimated before mitigation;
- the Student-t ν grid (R9);
- the Student-t CDF at d = 20 (R12).

**Constraints**:
- **No slowdown** of the existing marginal paths, measured with `benchmarks/cpu/run.sh`: no existing measurement (the same phase, method and sizes, on its fastest timed run) more than 5% slower than `development` on the same machine, with a measurement over 5% run again before it counts (SC-008). An existing phase that reaches fewer sizes because the copula phase takes a share of the time budget isn't a slowdown.
- **Determinism:** "identical" means bit-for-bit on the same backend, platform and library versions, and agreement within documented tolerances across them (FR-007, R22).
- **Accuracy:** conditional quantiles at p from 0.001 to 0.999 within a relative 1e-8, and conditional CDFs within 1e-10, while the interval probability is at least 1e-12; valid, best-effort results from there down to the 1e-300 rejection limit (FR-023). The Student-t CDF within an absolute 1e-4 for 2 ≤ d ≤ 20, and best-effort above (FR-024).
- **Compiled shapes:** only the data-driven row count is padded, to a power of two, so new row counts inside one band don't recompile the copula's own kernels (FR-012). Each fitted column's marginal quantile step compiles once per distinct n, as the existing fit does, and so do the short eager steps that read the unpadded (n, d) data before it is padded: the one recorded exception (Complexity Tracking). Tile, block, lattice and iteration sizes are fixed Enum values. The sizes and choices the caller makes (the number of query points, the sample size, the batch size B, the number K of conditions in a batch, d, the random source and each column's marginal entry kind, among those FR-012 lists) may compile anew, as elsewhere in the library, and the docstrings say which arguments do (research.md R16).
- **Bounded memory** (FR-015), through tiled evaluation: working memory never grows with the query count. Density evaluation doesn't grow with n. The empirical beta CDFs and conditional quantiles read one rank-lattice window per query and variable, which grows with √n_pad (R21).
- **Validity checks:** strictly positive densities inside the support, finite log densities, and correlation matrices that are positive definite (Cholesky against a documented floor).

**Scale/Scope**:
- **Design scale:** d from 2 to 20, n up to 100,000, and batches of B datasets that share n and d. Larger data works, but slower.
- **Delivery:** eight PRs, each one logical change.
- **New code:** about 9 library modules and about 11 test modules, plus two private methods in `metalog_jax/base/core.py`.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Gate | Status |
|---|---|---|
| **I. One library** | Lives in `metalog_jax/copula/`. Imports flow one way, and the root doesn't import the copula. Marginals are fitted by the existing `fit`/`fit_spt_metalog`, with no duplicated marginal logic. The two logit-scale methods the copula needs (`_ppf_logit`, `_logpdf_logit`) go into `metalog_jax/base/core.py`, the module that owns that logic, with its tests (R20). Additive only: no existing method, result or default changes. Runtime deps unchanged, and the special functions are implemented in-package and tested against scipy. Explicit Enums for family, dependence estimator, ν method and the marginal fit method, stored and serialized. Defaults are `MetalogFitMethod.Feasible` and `DEFAULT_TERM_ORDER`. Both families cite sources and use cases. | ✅ Pass |
| **II. Valid by construction** | `fit_copula` certifies every marginal, whether fitted or supplied, with the library's feasibility certificate, and raises otherwise. `loads` re-verifies. t correlation is checked by Cholesky against `_Floors.EIGENVALUE`, with Higham projection plus a `projected` flag. Empirical beta's density is a positive mixture, so it's strictly positive on (0,1)^d. Log densities are finite inside the support, and for a scenario inside the conditioned support. A rejected condition never returns a result, and `loads` validates IDs, saved ranks and conditions again. | ✅ Pass |
| **III. Independent references** | NumPy reference implementation of the empirical beta copula (tests only). scipy `betaincinv`, `gammaincinv`, `stats.t`, `stats.multivariate_t` (`logpdf`, `cdf`), `kendalltau`. Closed forms: τ = (2/π)·arcsin ρ, the t tail-dependence λ, and Dunnett–Sobel. `scipy.special.betainc` and `betaincc` for the rank-lattice recurrence. float64 throughout. Log space for every joint density. Cholesky solves, never inverses. Uniforms clamped by `_UniformClamp.EPS`, and copula-scale logits kept in the same range. Every tolerance commented. Docstring `References:` sections. | ✅ Pass |
| **IV. JAX-native** | Models are `flax.struct.dataclass`. Static fields: dimension, family, estimator, ν method, padded row count, marginal static fields. Leaves: ranks, mask, **row count n (traced, so a new n inside a power of two doesn't recompile the copula's kernels)**, correlation, ν, `projected`, variable IDs, conditioning arrays. Methods work under jit and vmap (over datasets via batched models, over conditioning patterns, and over seeds). `condition` takes a batch of conditions directly. Value checks use `assert_condition`. Both term orders, through `term_basis` in the existing fit. Inputs: lists, tuples, NumPy, JAX. | ✅ Pass for the copula's own code (see research R16 for `fit_copula` under transforms), with one exception recorded in Complexity Tracking: each fitted column's marginal quantile step, and the short eager steps that read the unpadded data before it is padded, compile once per distinct n |
| **V. Reproducible randomness** | All randomness from `jax.random` or the HDR PRNG. **Streams keyed by stable variable IDs** (`variable_ids`, required, stored and serialized): HDR `variable = id`, or `jax.random.fold_in(key, id)`. The empirical beta row choice uses a stored `row_stream_id`. Seeds are leaves. The internal Genz–Bretz lattice shifts come from a fixed documented key, so they're deterministic and not user randomness. Reordering variables leaves every stream unchanged. It also leaves empirical beta samples unchanged, and may change Student-t samples, as the spec allows and the docs state (R14). | ✅ Pass. This **was a failure** for the earlier position-based `variable + j` design, resolved 2026-12-09 (see spec Clarifications). |
| **VI. Tests and properties** | Every family; both term orders; all four boundedness types; Feasible, OLS and Lasso marginals; d = 2 and d > 2; independence and positive and negative dependence. Sklar property tests (uniform copula margins, KS of joint margins, rank invariance under increasing transforms, self-fit recovery), with strategies in `tests/property/strategies.py`. Tail, boundary, reordering and batch-equality tests (R19). `tests/unit/copula` mirrors the package, and the two `core.py` methods are tested in the marginal library's own tests. | ✅ Pass (planned) |
| **VII. Stable, documented API** | Exports through `metalog_jax.copula.__all__` (empty until the last PR). Round-trips `dumps`/`loads` and `save`/`load`. Copyright line and full Google docstrings with doctests. Tuning constants in `@unique` Enums. No issue numbers in repo files. An `automodule` entry for every new module, private helpers included, added by the PR that creates the module. `docs/source/copulas.ipynb`, `examples/copulas.py`, README. Minor release 3.1.0. | ✅ Pass (planned) |
| **Quality gates** | ruff, ty, interrogate, pydoclint, xenon/radon A, coverage ≥ 95% for the copula on its own, semgrep, bandit, license check, docs, notebooks, lowest-deps. CPU benchmark before and after for every PR that touches fitting, sampling or density. The copula's warm paths are held to SC-011, with three named risks measured in PRs 3, 4 and 5. | ✅ Pass (planned), with the same exception as Principle IV: the Performance gate blocks "an unbounded number of compilations", and each fitted column's marginal quantile step, and the short eager steps that read the unpadded data before it is padded, compile once per distinct n (Complexity Tracking) |

**Post-design re-check (after Phase 1, repeated 2026-12-10):** ✅ All gates pass, with one recorded exception. The design adds no runtime dependency, keeps every data-driven compiled shape of the copula's own kernels in a fixed Enum-defined set (sizes the caller chooses may compile anew, as Principle IV says since constitution 1.0.1), and keys every random stream by a stored ID. The exception is the marginal fits: `fit_copula` fits each column with the existing `fit`, whose quantile step compiles once per distinct n (research.md R16), so the row count does extend that compiled shape, and those of the short eager steps that read the unpadded (n, d) data before it is padded. The one change outside `metalog_jax/copula` is two private, additive methods in `core.py`, placed there because Principle I says marginal logic belongs to the module that owns it. Complexity Tracking holds the one exception.

**Principle IV's wording (closed by constitution 1.0.1, 2026-12-10):** Principle IV now says that its "fixed, documented set that the data cannot extend" limits sizes that come from the data, which must be padded or bucketed, and that sizes and choices the caller makes may compile anew, with the documentation saying which arguments do. Spec FR-012 cites it, and no longer states a reading of its own. The marginal quantile step and the short eager steps that read the unpadded data before it is padded compile per distinct row count, a size that comes from the data, so they stay the recorded exception.

**Re-check after the third clarification session (2026-12-10):** ✅ No gate changes. Rejecting a constant column is one more case of raising instead of returning an invalid model (Principle II), and it's a value check through `assert_condition` (Principle IV). The other two clarifications narrow wording the design already followed. No new exception is recorded.

## Project Structure

### Documentation (this feature)

```text
specs/001-metalog-copula/
├── plan.md              # This file
├── research.md          # Phase 0: algorithms and decisions
├── data-model.md        # Phase 1: models, enums, fields, validation
├── quickstart.md        # Phase 1: validation guide
├── contracts/
│   ├── python-api.md    # Public API contract
│   └── json-format.md   # Saved-file contract
├── checklists/          # requirements.md, reproducibility-conditioning.md
├── checklist-review.md  # Latest checklist review
└── tasks.md             # Phase 2 (/speckit-tasks; not created here)
```

### Source Code (repository root)

```text
metalog_jax/copula/
├── __init__.py          # Public exports (__all__ stays empty until the last PR)
├── enums.py             # CopulaFamily, ConditionMode, DependenceEstimator,
│                        #   DegreesOfFreedomMethod; private tuning Enums
├── _special.py          # betaincinv, gammaincinv, t_cdf, t_ppf, mvt_cdf (Genz–Bretz)
├── _ranks.py            # average ranks, power-of-two padding, Knight tau-b
├── _lattice.py          # rank-lattice recurrence: windowed beta CDFs and their complements
├── base.py              # MetalogCopula, ConditionalMetalogCopula: marginal x↔logit plumbing,
│                        #   stream-keyed uniforms, ID validation, JSON dispatch, save/load
├── empirical_beta.py    # EmpiricalBetaMetalogCopula + its conditional
├── student_t.py         # StudentTMetalogCopula + its conditional, Higham projection
└── fit.py               # fit_copula: marginal entries, certification, family dispatch

metalog_jax/base/core.py # + MetalogBase._ppf_logit and _logpdf_logit (private, additive)

tests/
├── unit/                         # + tests for the two core.py methods, in the existing core tests
├── unit/copula/
│   ├── reference.py              # NumPy reference implementations (tests only)
│   ├── test_special.py           # vs scipy.special / scipy.stats
│   ├── test_ranks.py             # ranks, padding, tau-b vs scipy.stats.kendalltau
│   ├── test_lattice.py           # vs scipy.special.betainc / betaincc, with and without ties
│   ├── test_empirical_beta.py
│   ├── test_empirical_beta_conditional.py
│   ├── test_student_t.py
│   ├── test_student_t_conditional.py
│   ├── test_fit.py               # marginal entries, validation, certification, batching
│   ├── test_sampling.py          # jax.random vs HDR, variable-ID streams
│   ├── test_serialization.py
│   └── test_public_api.py
├── integration/test_copula.py    # end-to-end; all boundedness types, fit methods, term orders
└── property/
    ├── strategies.py             # + copula strategies (fixed shapes and static fields)
    ├── copula_helpers.py         # shared fits, scenarios and checks for the copula properties
    ├── test_copula_sklar_properties.py       # Sklar invariants, padding exactness
    ├── test_copula_marginal_properties.py    # samples follow their marginals, conditions hold
    ├── test_copula_conditional_properties.py # free scenarios, batch of conditions
    └── test_copula_stream_properties.py      # streams under added or reordered variables

benchmarks/cpu/plan.json          # + a copula phase: the seven SC-011 operations, both families
benchmarks/gpu/plan.json          # + the same phase (every CPU phase must be a GPU phase)
benchmarks/gpu/run.py             # + a run_copula handler in the phase table
benchmarks/gpu/measure.py         # + a copula measurement kind, which both plans use
tests/gpu_benchmark/test_run.py   # + cases for the copula phase and the rebalanced shares
docs/source/api/modules.rst       # + an automodule entry per new module, private helpers included,
                                  #   added by the PR that creates the module
docs/source/copulas.ipynb         # user guide (last PR)
examples/copulas.py               # marimo app mirroring the notebook (last PR)
README.md                         # "Copulas" section (last PR)
NOTICE                            # only if third-party code is adapted (none planned)
```

**Structure Decision**: a single-package library. The copula is a subpackage that mirrors the existing layout: private helpers (`_special.py`, `_ranks.py`, `_lattice.py`) are underscore-prefixed, and every new module, the private helpers included, gets an `automodule` entry in the PR that creates it (Principle VII). Tests mirror the package under `tests/unit/copula`, and use the existing integration and property folders.

### Delivery (PR sequence)

Each PR is complete, with tests, docstrings, doctests and an `automodule` entry for each module it creates. Each passes `make ci`, and each that touches fitting, sampling or density reports CPU benchmarks.

1. `_special.py` (betaincinv, gammaincinv, t_cdf, t_ppf, each with its logit-scale form), `enums.py`, `_ranks.py` (ranks, padding, Knight tau-b), and the two logit-scale methods in `metalog_jax/base/core.py` with their tests.
2. Empirical beta: `_lattice.py`, `base.py`, `empirical_beta.py` (joint, including the joint CDF), `fit.py` (all marginal entry kinds, variable IDs), serialization with load-time ID checks, and the copula benchmark phase. Benchmarks the fit, `rvs`, `logpdf` and `cdf` against SC-011.
3. Empirical beta conditionals, including batches of conditions and load-time condition checks. Benchmarks `condition`, conditional `rvs` and conditional `ppf` against SC-011 (risk: R7).
4. Student-t: fit (tau-b → ρ, Higham, ν grid), density, sampling, equality conditionals. Benchmarks against SC-011 (risk: R9).
5. `mvt_cdf` (Genz–Bretz) → the Student-t `cdf`, `copula_cdf` and `*_with_error`. Benchmarks against SC-011 (risk: R12).
6. HDR sampling for both families, joint and conditional, and sampling batched over seeds and HDR coordinates. Benchmarks `rvs` and conditional `rvs` against SC-011 again.
7. Batched (B, n, d) fits and conditions on batched models, for both families.
8. Public `__all__`, a check that every copula module has its `automodule` entry, notebook, marimo app, README, and the 3.1.0 version bump.

PRs 6 and 7 are separate because reproducible sampling and batched fitting are independent stories (US5 and US6), and the constitution asks for one logical change in each pull request.

## Complexity Tracking

One exception. It touches two rules: Principle IV, and the Performance gate in Engineering Standards and Quality Gates. Nothing else to justify.

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|--------------------------------------|
| **Principle IV, "compiled shapes MUST come from a fixed, documented set that the data cannot extend".** `fit_copula` fits each column with the existing `fit` on the unpadded column. `MetalogInputData.from_values` takes that column's 105 quantiles with `jnp.quantile`, so this one step compiles once for each distinct row count n. A new n inside a power-of-two band therefore compiles it again, for each fitted column. So do the short eager steps that read the unpadded (n, d) data before it is padded: the finite and constant-column checks, the column slices, a supplied marginal's support check, and the padding itself. **The same fact, against the Performance gate, "an unbounded number of compilations blocks the merge":** the number of compilations of these steps grows with the number of distinct row counts a user fits, so the data doesn't bound it. The exception covers these steps only. A reviewer applying the gate to any PR from PR 2 on treats these steps as excepted, and every other compilation as still subject to the gate. | Principle I and FR-002: marginals MUST be fitted by the package's own code, with no marginal logic duplicated in the copula. The existing fit is that code, and it takes the column at its true length. The exception is narrow: one sort of n values per fitted column, and the short eager steps that read the data before the padding gives it a band's shape. The regression on the 105 quantiles doesn't depend on n, a supplied pre-fitted marginal has no quantile step, and every kernel of the copula itself (ranks, tau-b, density, CDF, sampling, conditioning) still compiles once per band (SC-007, tested in tasks.md T088). A user fitting the same columns with `fit` directly pays the same compilation. | **Padding the column before the fit:** the quantiles of a padded column aren't the column's quantiles, so the marginal would change. **A masked quantile inside the copula:** that's marginal logic duplicated outside the module that owns it, which Principle I forbids. **A padded, masked quantile path in `metalog_jax/base/data.py`:** the right long-term fix, but it changes an existing fitting path, so Principle I sends it to its own pull request, and it may be a numerical change. It can follow this feature without a break. **Taking the quantiles on the host with NumPy:** `fit_copula` would stop working under `jax.jit` and `jax.vmap`, which Principle IV requires. |
