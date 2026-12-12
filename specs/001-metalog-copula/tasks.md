---

description: "Task list for the metalog_jax.copula feature"
---

# Tasks: Copulas with Metalog Marginals

**Input**: Design documents from `specs/001-metalog-copula/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/python-api.md](contracts/python-api.md), [contracts/json-format.md](contracts/json-format.md), [quickstart.md](quickstart.md)

**Revised**: 2026-12-10, regenerated after the spec's second clarification session. It replaces the 2026-12-09 list, and the task IDs changed. Updated in place the same day for the third session (a constant column is rejected; a conditioned scenario guarantees only its streams under reordering; a negative row stream ID is rejected): T022, T034, T043, T058, T063, T080 and T088 changed, and no task ID moved. Updated again after `/speckit-analyze`: T099 changed; T020, T022, T028, T034, T043, T051, T058, T064, T067, T074, T077, T080, T084, T088 and T092 gained a clause; T005 lost its [P] marker, and T011, T076 and T103 gained a clause; and T108 was added to Phase 9, so it's out of numeric order there. Updated after the second `/speckit-analyze` the same day: T109, T110 and T111 were added, one for each PR that creates modules, so they're out of numeric order too, and T099 became a check; T035, T054, T071, T078 and T095 now name the benchmark runner, both plans and their tests; T016 and T105 changed, and the Format section gained the benchmark rule; T027, T058, T059, T068 and T069 gained a clause for FR-015; T030, T036, T039, T044, T046 and T049 gained a clause for the checks at load and at `condition()`; T094 names the rest of FR-012's list; and "equal" was replaced by "identical" or "matches" in T006, T009, T020, T021, T022, T025, T036, T058 and T077. Updated after the third `/speckit-analyze`: T001 now needs a clean working tree and says where the design documents are committed; T011 and T070 treat the eigenvalue floor as behavior that can only go down (FR-028); and T046 and T060 gained reload cases for FR-028.

**Tests**: Required. Constitution Principle VI makes this test-first: each phase's tests are written before its implementation, and must fail before it. Test classes subclass `absltest.TestCase` or `parameterized.TestCase`, use `named_parameters` and `numpy.testing`, and comment every tolerance. Every new test module starts with `# Copyright: Travis Jefferies 2026` and a module docstring.

**"Identical"** in a task means bit-for-bit on one backend, platform and set of library versions, asserted with `numpy.testing.assert_array_equal` (research.md R22). "Matches" means within a commented tolerance. No task states a comparison as "equal" or "equals": each says which of the two it means. Padded against unpadded evaluation, tiled against untiled, and a reload after a tuning Enum changed are "matches": a new padding changes the shapes that sums reduce over and the size of the rank-lattice window, so bit equality isn't promised there (research.md R22).

**`make ci`**: run once per PR, at the PR's last task, not after every change. A PR isn't ready to merge until `make ci` passes.

**Organization**: One phase per user story, in priority order. Each phase is a testable increment. The [PR mapping](#pr-mapping) ties phases to the plan's eight pull requests.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (a different file, and no dependency on an unfinished task)
- **[Story]**: the user story (US1–US6) the task serves
- **Field citations** use `data-model.md` `Entity.field`. The data model is the canonical source for each field's kind (static or leaf), type, shape and constraint, and tasks don't repeat them.
- **Tolerances** against a reference come from contracts/python-api.md § Tolerances. A test that needs a looser one says why in its comment, and updates that table in the same PR.
- **Rn** means section Rn of research.md, which holds the algorithm, its reference and its tuning Enum.
- **Docs** in an implementing task lists what the task's code must carry beyond the defaults. The defaults (Principles III and VII) apply to every task: a new module gets `# Copyright: Travis Jefferies 2026` and a module docstring listing `Classes:`, `Functions:` and `See Also:`; every module, class, method and function gets a Google docstring, with `References:` where an algorithm is cited, and `>>>` examples that doctest runs as shown. A new module's `automodule` entry lands in the PR that creates the module (T109, T110, T111).
- **Model classes** are `flax.struct.dataclass` types. Their invariants are checked with `assert_condition` or chex assertions only, never a bare `assert` or a Python branch on a traced value, and `__post_init__` accepts tracers, `None` and `ShapeDtypeStruct` fields (Principle IV).
- **Benchmark runs** compare `development` with the branch measurement by measurement (SC-008): the same phase, method and sizes, for each measurement both runs reached, on its steady time (`steady_s`, the fastest timed run). A measurement more than 5% slower is run again, and counts only if the second run is over too. The harness gives each phase a share of the time budget, so the existing phases may reach fewer sizes once the copula phase takes its share: that isn't a slowdown. An SC-011 line the harness skipped or cut short for lack of time is neither met nor missed: it wasn't measured. Run again with a larger `--minutes`, or with `--plan` pointing at a scratch plan that holds only the copula phase, until every line is measured.

## Path Conventions

Single-package library: `metalog_jax/copula/` for code, `tests/unit/copula/`, `tests/integration/` and `tests/property/` for tests, from the repository root (plan.md § Project Structure).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: the package skeleton and the coverage gates.

- [X] T001 Start from a clean working tree: `git status --short` shows no change to a tracked file. If it does (for example edits to `Makefile` or `CONTRIBUTING.md`, which T004 and T103 change too), stop and ask the maintainer to commit or stash them; never discard them, and never carry them into PR 1. The design documents (`specs/001-metalog-copula/`) and `.specify/`, with constitution 1.0.1, reach `development` in their own docs pull request before PR 1, on the maintainer's go-ahead: Governance makes a constitution amendment a pull request, and T108 reviews the committed file. Each later PR commits its own check-offs in `specs/001-metalog-copula/tasks.md`. Then run `git fetch origin`, then `git switch --no-track -c feature/copula-foundations origin/development`, then point its upstream at `origin/<same name>` without pushing: `git config branch.feature/copula-foundations.remote origin` and `git config branch.feature/copula-foundations.merge refs/heads/feature/copula-foundations`. Run `uv sync --all-groups` at the repository root. Push only after the maintainer's go-ahead
- [X] T002 Create `metalog_jax/copula/__init__.py` with an empty `__all__`. Docs: module docstring (Sklar's theorem, the two families) with `References:` (Sklar 1959; Segers, Sibuya & Tsukahara 2017; Demarta & McNeil 2005). Leave `metalog_jax/__init__.py` unchanged
- [X] T003 [P] Create `tests/unit/copula/__init__.py` and `tests/unit/copula/reference.py` (module docstring: test-only NumPy and scipy reference implementations; nothing in `metalog_jax/` may import it)
- [X] T004 [P] Enforce `metalog_jax/copula`'s own ≥ 95% branch coverage and ≥ 95% docstring coverage in `Makefile` and `.github/workflows/quality-gate.yml` (SC-009; constitution follow-up TODO)
- [X] T005 Write the import-isolation test in `tests/unit/copula/test_public_api.py`, after T003 has created the `tests/unit/copula` package: in a fresh subprocess, `import metalog_jax` leaves `metalog_jax.copula` out of `sys.modules` (FR-029)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: enums, special functions, ranks, and the two logit-scale marginal methods that every story needs (plan.md PR 1).

**⚠️ CRITICAL**: no user story work starts until this phase is complete.

### Tests (write first; they must fail)

- [X] T006 [P] Write `tests/unit/copula/test_enums.py`: the public enums `CopulaFamily`, `DependenceEstimator`, `DegreesOfFreedomMethod` and `ConditionMode` are `CustomIntEnum`s with the members and integer values in data-model.md § Public enums; every private tuning Enum in R17 exists and is `@unique`; `_Floors.LOG_INTERVAL_PROBABILITY` is identical to log(1e-300) and `_UniformClamp.EPS` to 2⁻⁵³
- [X] T007 [P] Write `betaincinv` and `gammaincinv` tests in `tests/unit/copula/test_special.py` against `scipy.special.betaincinv` and `scipy.special.gammaincinv`: the R1 ranges (a, b ∈ [0.5, 1e5], p from 1e-300 to 1 − 1e-16, relative error ≈ 1e-12); the two-sided form of R1 (the solver takes p and 1 − p and returns x and 1 − x, each to full relative precision, the 1 − x side checked against `scipy.special.betaincinv(b, a, 1 − p)`); round trips through `betainc`/`gammainc`; results identical eagerly, under `jax.jit` and under `jax.vmap`
- [X] T008 Add `t_cdf` and `t_ppf` tests to `tests/unit/copula/test_special.py` against `scipy.stats.t` for ν from 0.5 to 1e6 in both tails (R2): `cdf`/`ppf`; the logit-scale forms (the CDF returned as a logit against `logcdf − logsf`, and the quantile taken from a logit against `ppf`/`isf` on the small side, for logits up to ±600); `t_ppf(t_cdf(x)) ≈ x`; identical under `jax.jit` and `jax.vmap`
- [X] T009 [P] Write `tests/unit/copula/test_ranks.py`: average ranks identical to `scipy.stats.rankdata(method="average")` with heavy ties; padding to the next power of two ≥ `_RankPadding.MIN_ROWS`, real rows first, with the right mask; Kendall tau-b matches `scipy.stats.kendalltau(variant="b")`, to a commented tolerance, on untied, heavily tied and padded data and for all d(d−1)/2 pairs; two row counts in one power-of-two band share one compiled function, with n traced (R4, R5)
- [X] T010 [P] Add tests for `MetalogBase._ppf_logit` and `MetalogBase._logpdf_logit` to `tests/unit/base/test_core.py` (R20 § Reference), for all four boundedness types, both term orders, and an SPT metalog: in the interior, `_ppf_logit(logit(y))` matches `ppf(y)` and `_logpdf_logit(logit(y))` matches `logpdf(y)`; in the tails, where y rounds, they match a NumPy evaluation of the quantile function at the logit (Keelin 2016); the round trip `_cdf_logit(_ppf_logit(t))` = t for |t| up to 600, where the value doesn't round to a finite bound (R20); both work under `jax.jit` and `jax.vmap`

### Implementation

- [X] T011 Implement `metalog_jax/copula/enums.py`: the four public enums with the members and values in data-model.md § Public enums, and every private tuning Enum of R17 (`_RankPadding`, `_Blocks`, `_RankLattice`, `_InverseBeta`, `_InverseGamma`, `_ConditionalPpf`, `_DfGrid`, `_Higham`, `_Floors`, `_UniformClamp`, `_MvtCdf` with placeholder `POINTS`/`SHIFTS` until T076), each `@unique` and read through `.value`. Members of one `@unique` Enum need distinct values, and Python compares an integer with an equal float as the same value: give the `_MvtCdf` placeholders two different values, neither equal to `SHIFT_SEED` nor to `ERROR_MULTIPLIER` (3.0, so not the integer 3). Docs: a docstring per Enum stating each member's meaning and source; `_Floors.LOG_INTERVAL_PROBABILITY` and `_Floors.EIGENVALUE` each documented as behavior that can only go down, because load checks saved files against them (R15, FR-028)
- [X] T012 Implement `betaincinv` (R1) and `gammaincinv` (R3) in `metalog_jax/copula/_special.py`: a closed-form starting point, Halley steps with a bracket and bisection fallback under `lax.fori_loop`, iteration counts from `_InverseBeta`/`_InverseGamma`, and for `betaincinv` the two-sided in-and-out form of R1. Docs: `References:` (Majumder & Bhattacharjee 1973; Cran, Martin & Thomas 1977; DiDonato & Morris 1986)
- [X] T013 Implement `t_cdf` and `t_ppf` in `metalog_jax/copula/_special.py` through the beta relation, evaluated on the small side in both tails, each with its logit-scale form (R2). Docs: `References:` (Abramowitz & Stegun 1964, 26.7.1)
- [X] T014 [P] Implement `metalog_jax/copula/_ranks.py`: average ranks; power-of-two padding with a static n_pad, a traced n, real rows first and a mask (R5); exact Kendall tau-b by vectorized radix inversion counting with tie counts, padded rows sorted last, pairs vmapped in `_Blocks.TAU_PAIRS` blocks (R4). Docs: `References:` (Kendall 1945; Knight 1966)
- [X] T015 [P] Add the private methods `_ppf_logit` and `_logpdf_logit` to `MetalogBase` in `metalog_jax/base/core.py` with the formulas of R20, built on the existing `_unbounded_ppf_at_logit` and `_from_unbounded`. Additive only: no existing method, result or default changes, and no existing path calls them. Docs: Google docstrings with `References:` (Keelin 2016) and doctests
- [X] T109 Add the `automodule` entries for PR 1's new modules to `docs/source/api/modules.rst`, in a new "Copulas" section: `metalog_jax.copula`, `metalog_jax.copula.enums`, `metalog_jax.copula._special` and `metalog_jax.copula._ranks`. Principle VII gives every new module an entry, private ones too, and the pull request template has a box for it, so the entries arrive with the modules and don't wait for PR 8. `make docs` builds them without warnings
- [X] T016 Run `benchmarks/cpu/run.sh` on `development` and on the branch for PR 1, on the same machine, because `metalog_jax/base/core.py` changed. Record the hardware and both sets of numbers in the PR body, never in commits. Apply the SC-008 rule, measurement by measurement (Format, Benchmark runs): no existing measurement more than 5% slower, a measurement over 5% run again before it counts
- [X] T017 Run `make ci` once at the repository root for PR 1 and fix every failure

**Checkpoint**: PR 1 is ready to merge only when T017's `make ci` passes; `__all__` is still empty.

---

## Phase 3: User Story 1 - Fit a joint distribution from data, then sample and evaluate it (Priority: P1) 🎯 MVP

**Goal**: `fit_copula` on an (n, d) sample with the empirical beta family, then `rvs`, `logpdf`, `pdf`, `cdf` and the `copula_*` methods, with jax.random sampling.

**Independent Test**: quickstart.md scenarios 1, 2 (empirical beta part) and 3: fit 5,000 rows of known dependence; joint samples reproduce Kendall's τ within ±0.03; each column passes KS against its marginal; densities and CDFs match the NumPy reference.

### Tests for User Story 1 (write first; they must fail)

- [X] T018 [US1] Starting PR 2 per the PR mapping: add the empirical beta reference to `tests/unit/copula/reference.py`: copula density, CDF and sampling from ranks, written directly from Segers, Sibuya & Tsukahara (2017) eqs. (2.2)–(2.4) with `scipy.stats.beta`, one `betainc` per row
- [X] T019 [P] [US1] Write `tests/unit/copula/test_lattice.py` (R21 § Reference): I_u and 1 − I_u at every lattice point match `scipy.special.betainc` and `betaincc` to a commented relative tolerance, for u from 1e-12 to 1 − 1e-12 given as logits, with and without ties (integer and half-integer chains), at n_pad ∈ {64, 4,096, 131,072}; both chain ends are right (the exact integer ends, and the two half-integer `betainc` ends); points below the window give 1 and points above it 0; two row counts in one band share one compiled function; identical under `jax.jit` and `jax.vmap`
- [X] T020 [P] [US1] Write stream tests in `tests/unit/copula/test_sampling.py` (R14, FR-018, FR-019): a variable's jax.random uniforms are identical to `_jax_uniforms(jax.random.fold_in(PRNGKey(seed), id), size)`; the empirical beta row choice draws from `row_stream_id`'s stream; every uniform lies in [`_UniformClamp.EPS`, 1 − EPS]; adding a variable leaves the others' uniform streams identical, and a higher new ID moves the default row stream; refitting with the columns reordered (same IDs, same `row_stream_id`) gives identical `rvs` and `copula_rvs` with the columns permuted, and identical marginals in the new order; until T084, `rvs` and `copula_rvs` given HDR `prng_params` raise `NotImplementedError` (T080 replaces this case)
- [X] T021 [US1] Write `tests/unit/copula/test_empirical_beta.py`: `copula_logpdf`, `copula_pdf`, `copula_cdf`, `logpdf`, `pdf` and `cdf` against the T018 reference for d ∈ {2, 4} and independent, +0.8 and −0.6 dependence, with and without ties; padded matches unpadded (R22); more queries than `_Blocks.QUERY`/`_Blocks.CDF_QUERY` and more rows than `_Blocks.ROW` match the untiled result, and working memory read from `memory_analysis().temp_size_in_bytes` of the compiled evaluation, skipped with a reason where the backend doesn't report it (FR-015): for `copula_logpdf` and `logpdf`, the same at (n_pad, M) = (2¹², 2¹⁰) and (2¹⁶, 2¹⁴); for `copula_cdf` and `cdf`, the same at M = 2¹⁰ and 2¹⁴ for one n_pad, and at n_pad = 2¹⁶ at most 4 times its size at 2¹² (the ratio of the rank-lattice windows, R21); density > 0 and log density finite inside the support, −∞ outside (FR-014); CDF in [0, 1] and non-decreasing in every coordinate; uniform copula margins on tie-free data, and a d = 2 density integrating to 1 with and without ties (SC-003; with ties the margins of the average-rank copula aren't uniform, R6); `rvs` shape `(size, d)`, finite and inside every support at clamped uniforms (FR-019), with τ within sampling error. **Transforms:** each evaluator and sampler gives identical results eagerly and under `jax.jit`, and works under `jax.vmap` over query points; `jax.eval_shape` on model construction succeeds
- [X] T022 [P] [US1] Write `tests/unit/copula/test_fit.py` for 2-D input: each marginal-entry kind in data-model.md § Marginal entry (one entry broadcast; per-column `MetalogParameters`, `SPTMetalogParameters`, and fitted `Metalog`/`SPTMetalog` used unchanged); the defaults `MetalogFitMethod.Feasible` and `DEFAULT_TERM_ORDER` (FR-004); `variable_ids` given as a list, a tuple and an integer array; the shared and empirical beta rows of the Raises table in contracts/python-api.md § Fitting, each with its error type and, where the table says so, the column named (leaving `row_stream_id` given for `STUDENT_T` and `df` ≤ 0 to T058); a constant column (every row the same value) rejected with the column named, once with a fitted marginal and once with a supplied pre-fitted one, while a heavily tied column that isn't constant is accepted (FR-010, R13); a fitted column identical to `fit(MetalogInputData.from_values(column, DEFAULT_Y, False), params)` run on its own; `row_stream_id` defaulting to max(ids) + 1; two fits of tied data giving identical models (FR-007); until their own tasks land, `family=CopulaFamily.STUDENT_T` (T067) and 3-D `data` (T092) raise `NotImplementedError` when traced, a case T058 and T088 replace. **Transforms (R16):** `checkify.checkify(jax.jit(fit_copula, static_argnames=("family",)))` gives the same model as an eager call, its value checks surfacing as checkify errors and its shape checks as `ValueError` at trace time; `jax.vmap(fit_copula)` over the data argument matches the per-dataset fits
- [X] T023 [P] [US1] Write `tests/integration/test_copula.py` for quickstart.md scenarios 1, 2 (empirical beta part) and 3: `scipy.stats.multivariate_t` data mapped through exp, logistic and identity; all four boundedness types × Feasible, OLS and Lasso × both term orders; KS of each sampled column against its marginal; a supplied pre-fitted marginal kept identical, and a data value outside its support failing with column 0 named
- [X] T024 [P] [US1] Add copula strategies to `tests/property/strategies.py`: d from (2, 4), n, boundedness, term order and dependence (independent, +0.8, −0.6) drawn from short fixed lists, with distinct non-negative variable IDs
- [X] T025 [US1] Write `tests/property/test_copula_properties.py` for empirical beta: the Sklar invariants of Principle VI (uniform copula-sample margins, on tie-free data (SC-003, R6); KS of joint-sample margins; τ invariant under strictly increasing transforms; self-fit recovery) and padded outputs matching unpadded ones

### Implementation for User Story 1

- [X] T026 [US1] Implement the abstract `MetalogCopula` in `metalog_jax/copula/base.py` with fields `data-model.md` `MetalogCopula.marginals`, `MetalogCopula.dim`, `MetalogCopula.family`, `MetalogCopula.estimator` and `MetalogCopula.variable_ids`, the invariants of data-model.md § MetalogCopula, and the one private ID-validation function of R14 (IDs distinct and non-negative; `row_stream_id` non-negative and equal to none of them), raising `ValueError` on a direct call and through `assert_condition(..., error=ValueError)` under transforms. `fit_copula` (T034) and `loads` (T038) both call it. Docs: `References:` (Sklar 1959; Nelsen 2006)
- [X] T027 [US1] Implement the marginal plumbing in `metalog_jax/copula/base.py` on the logit scale (R20): a value goes to the copula through `_checked_cdf_logit`, and comes back through `_ppf_logit`, with the marginal log density from `_logpdf_logit`; `logpdf`, `pdf`, `cdf` and `rvs` are built on abstract logit-scale kernels; the public `copula_logpdf`, `copula_pdf`, `copula_cdf` and `copula_rvs` take and return u and convert at the edge; copula-scale logits are clamped to ±logit(`_UniformClamp.EPS`) before the marginal quantile (FR-019); `logpdf` is −∞ outside the support. Docs: the shapes in contracts/python-api.md § MetalogCopula, and which arguments may compile anew (FR-012). Each evaluator runs its marginal conversions tile by tile with its kernel, through the same fixed-size query tiles (`_Blocks.QUERY`, or `_Blocks.CDF_QUERY` for CDFs), never over the whole query array at once, so no temporary grows with the number of points (FR-015)
- [X] T028 [US1] Implement the uniform provider in `metalog_jax/copula/base.py`: per-ID jax.random uniforms through `jax.random.fold_in`, plus a stream for one more ID (the row stream), clamped by `_UniformClamp.EPS` (R14), with the seed a leaf. Every family's `rvs` draws through this provider. Until T084 extends it with HDR, HDR `prng_params` raise `NotImplementedError`, a static check on the parameter type, with a message saying HDR sampling isn't built yet
- [X] T029 [P] [US1] Implement `metalog_jax/copula/_lattice.py` (R21): the per-model lattice constants, and the windowed chain that returns I_u and 1 − I_u, each from positive sums, at every lattice point of a `lax.dynamic_slice` window of `_RankLattice.WINDOW` × √n_pad points, with the integer and half-integer chain ends, taking the query as a logit. Docs: `References:` (DLMF §8.17(iv); Marchal & Arbel 2017; Segers, Sibuya & Tsukahara 2017)
- [X] T030 [US1] Implement `EmpiricalBetaMetalogCopula` in `metalog_jax/copula/empirical_beta.py` with fields `data-model.md` `EmpiricalBetaMetalogCopula.num_padded_rows`, `EmpiricalBetaMetalogCopula.ranks`, `EmpiricalBetaMetalogCopula.mask`, `EmpiricalBetaMetalogCopula.num_rows`, `EmpiricalBetaMetalogCopula.log_beta_norm`, `EmpiricalBetaMetalogCopula.lattice_log_norm` and `EmpiricalBetaMetalogCopula.row_stream_id`, the invariants of data-model.md § EmpiricalBetaMetalogCopula, the properties in contracts/python-api.md, and a constructor that builds the padding, mask, `log_beta_norm` and `lattice_log_norm` from unpadded ranks. The constructor checks the unpadded ranks through `assert_condition(..., error=ValueError)`: finite, each a multiple of ½ from 1 to n, and each column summing to n(n + 1)/2. `fit_copula` (T034) and `loads` (T039) both build the model through it, so a hand-edited file can't load as an invalid model (FR-026). Docs: `References:` (Segers, Sibuya & Tsukahara 2017)
- [X] T031 [US1] Implement the copula density kernel in `metalog_jax/copula/empirical_beta.py` (R6): from logits, the [log_sigmoid(T) | log_sigmoid(−T)] matrix multiply against [R − 1 | n − R] minus `log_beta_norm`, an online logsumexp across row tiles, tiled by `_Blocks.QUERY` × `_Blocks.ROW` with the queries padded to whole tiles (R22), padded rows weighted −∞. Docs: `References:` (Segers, Sibuya & Tsukahara 2017, eq. 2.4)
- [X] T032 [US1] Implement the copula CDF kernel in `metalog_jax/copula/empirical_beta.py` (R6, R21): one T029 chain per query point and variable, then each row gathers its d factors by lattice index and multiplies them, and the masked mean over rows, tiled by `_Blocks.CDF_QUERY` and `_Blocks.ROW`. Docs: `References:` (Segers, Sibuya & Tsukahara 2017, eq. 2.2)
- [X] T033 [US1] Implement the sampling kernel in `metalog_jax/copula/empirical_beta.py` (R6): the row i = min(⌊u_row·n⌋, n − 1) from the row stream, then the two-sided `betaincinv` per variable on its ID's stream, turned into a logit, through the T028 provider. Nothing in a variable's sample may depend on another column or sum over variables (R14). Docs: `References:` (Segers, Sibuya & Tsukahara 2017); the reordering guarantee and its scope (FR-018)
- [X] T034 [US1] Implement `fit_copula` for 2-D input and `CopulaFamily.EMPIRICAL_BETA` in `metalog_jax/copula/fit.py`, with the signature and Raises table of contracts/python-api.md § Fitting: argument validation; marginal entries per data-model.md § Marginal entry, each column fitted by its own call (never stacked with other columns) on the unpadded column, after a static check that n ≥ 2 and n ≥ each fitted column's `num_terms`, or used unchanged (R13); certification naming the column; the support and non-finite checks through `assert_condition`; the constant-column check of R13 (max == min over the column's true n rows, for a fitted or a supplied marginal, naming the column) through `assert_condition`, before the ranks are computed; ranks and padding; IDs validated by the T026 function and stored per `data-model.md` `MetalogCopula.variable_ids` and `EmpiricalBetaMetalogCopula.row_stream_id`; `DependenceEstimator.EMPIRICAL_RANKS` stored. Until their own tasks land, `CopulaFamily.STUDENT_T` (T067) and 3-D `data` (T092) raise `NotImplementedError` at trace time, both static checks. The value checks raise `ValueError` on a direct call, through `assert_condition(..., error=ValueError)`. It works under `checkify.checkify(jax.jit(...))` and `jax.vmap` (R16). Docs: `References:` (Sklar 1959; Keelin 2016; Segers, Sibuya & Tsukahara 2017); which arguments may compile anew (FR-012)
- [X] T035 [P] [US1] Add a `copula` phase to the benchmark harness (R18), writing its `tests/gpu_benchmark/test_run.py` cases first: the phase in `benchmarks/cpu/plan.json` and in `benchmarks/gpu/plan.json` (the existing `test_cpu_plan` needs every CPU phase to be a GPU phase too), with each plan's shares rebalanced to sum to 1.0; a `run_copula` handler in the phase table of `benchmarks/gpu/run.py`, which has no entry for an unknown phase; and a `copula` kind in `MEASUREMENTS` in `benchmarks/gpu/measure.py`. The lines: the empirical beta fit (B = 1), `rvs` of 10,000, `logpdf` at 10,000 points and `cdf` at 1,000 points, at n ∈ {1,000, 10,000, 100,000} and d ∈ {2, 5, 20}, timed by the harness's existing first-run-then-fastest-of-3 protocol. A line that doesn't fit the phase's time is recorded as skipped, as the other phases do. Don't build or run the GPU image locally
- [X] T110 [US1] Add the `automodule` entries for PR 2's new modules to the "Copulas" section of `docs/source/api/modules.rst`: `metalog_jax.copula._lattice`, `metalog_jax.copula.base`, `metalog_jax.copula.empirical_beta` and `metalog_jax.copula.fit` (Principle VII)

**Checkpoint**: User Story 1 works on its own: the MVP.

---

## Phase 4: User Story 2 - Save and reload a joint model (Priority: P2)

**Goal**: `dumps`/`loads` and `save`/`load` for empirical beta models in the format of contracts/json-format.md.

**Independent Test**: quickstart.md scenario 4 (model part): a reloaded model gives identical `logpdf`, `cdf` and `rvs` (same seed), and the JSON holds ranks but no data values.

### Tests for User Story 2 (write first; they must fail)

- [X] T036 [P] [US2] Write `tests/unit/copula/test_serialization.py` for empirical beta models: identical outputs after `dumps`/`loads` and `save`/`load`; `ranks` unpadded and in row order, no data values, and no `mask`, `log_beta_norm` or `lattice_log_norm` in the JSON; each marginal stored as `{"type", "model": json.loads(marginal.dumps())}`; enums stored by integer value; outputs that match, within the tolerances table, after patching `_RankPadding.MIN_ROWS` before loading (FR-028; a new padding isn't bit-for-bit, R22); `ValueError` for an unknown `format`, a `format_version` above 1, and unknown or missing keys; marginals re-certified on load; a file edited to have duplicate or negative variable IDs, or a `row_stream_id` that is negative or equal to a variable ID, fails to load with the same `ValueError` as the fit (FR-018, FR-026); a file edited so that a rank is non-finite, below 1, above n or not a multiple of ½, so that a column of ranks no longer sums to n(n + 1)/2, or so that `ranks` doesn't have `num_rows` rows of d values, fails to load with `ValueError` (FR-026); `dumps` on a batched model (from `jax.vmap(fit_copula)`) raises `ValueError`
- [X] T037 [P] [US2] Add quickstart.md scenario 4 (model part) to `tests/integration/test_copula.py`

### Implementation for User Story 2

- [X] T038 [US2] Implement the envelope in `metalog_jax/copula/base.py`: `dumps`, the `MetalogCopula.loads` classmethod dispatching on `family`, and `save`/`load` with `pathlib.Path`, per contracts/json-format.md § Joint model and § Loading rules: key checks following `_check_serialized_keys`; marginals rebuilt with `Metalog.loads`/`SPTMetalog.loads` by `type`, then re-certified; IDs validated again by the T026 function; `ValueError` from `dumps` on a batched model. Docs: a round-trip doctest; the scope of "identical" (FR-007)
- [X] T039 [US2] Implement the `EMPIRICAL_BETA` `parameters` block in `metalog_jax/copula/empirical_beta.py` per contracts/json-format.md: write `data-model.md` `EmpiricalBetaMetalogCopula.num_rows`, the unpadded `EmpiricalBetaMetalogCopula.ranks` and `EmpiricalBetaMetalogCopula.row_stream_id`; on load, rebuild `num_padded_rows`, `mask`, `log_beta_norm` and `lattice_log_norm` through the T030 constructor, which validates the ranks again (FR-026), after a shape check that `ranks` has `num_rows` rows of d values
- [X] T040 [US2] Run `benchmarks/cpu/run.sh` on `development` and on the branch for PR 2, on the same machine; record the hardware and both sets of numbers in the PR body, never in commits; apply the SC-008 rule to the existing phases; check the empirical beta fit, `rvs`, `logpdf` and `cdf` against SC-011 (≤ 10 s each at n = 100,000 and d = 20)
- [X] T041 [US2] Run `make ci` once at the repository root for PR 2 and fix every failure

**Checkpoint**: User Stories 1 and 2 work. PR 2 is ready to merge only when T041's `make ci` passes.

---

## Phase 5: User Story 3 - Condition on a scenario and query it (Priority: P3)

**Goal**: `condition(modes, lower, upper)` on empirical beta models with `FREE`, `EQUAL` and `INTERVAL` modes, one condition or a batch of K, and the conditional `rvs`, `logpdf`, `pdf`, `cdf`, `ppf` and serialization.

**Independent Test**: quickstart.md scenarios 5 (empirical beta part) and 6: every conditional sample satisfies its conditions, `ppf` matches the reference down to an interval probability of 1e-12, and a reloaded scenario gives identical results.

### Tests for User Story 3 (write first; they must fail)

- [X] T042 [US3] Starting PR 3 per the PR mapping: add the empirical beta conditional reference to `tests/unit/copula/reference.py` (R7 § Reference): row weights, each dimension's conditional CDF, the conditional density, and quantiles by `scipy.optimize.brentq`, working on the small side for tail intervals (`scipy.special.betaincc` and the marginal's logit) so it can check a relative 1e-8
- [X] T043 [US3] Write `tests/unit/copula/test_empirical_beta_conditional.py`: mixed modes against T042 for d ∈ {2, 4}; samples with `EQUAL` columns repeating the value, `INTERVAL` columns inside (lower, upper] and `FREE` columns varying; `ppf` within a relative 1e-8 of the brentq quantiles, and `cdf(ppf(p)) = p` within 1e-10 (spec US3 scenario 3); all `FREE` matching the unconditional model, and an `INTERVAL` from −∞ to +∞ matching `FREE` and stored as given (FR-021); all `EQUAL` (samples repeat, `cdf` steps, `ppf` returns the values, `logpdf` is 0); `logpdf` finite inside the conditioned support and −∞ outside it; output shapes per data-model.md § Output shapes; each non-`EQUAL` variable drawing from its ID's stream, the row choice from the row stream, and an `EQUAL` variable drawing nothing; after a refit with the columns reordered (same IDs, same `row_stream_id`) and the same condition, each non-`EQUAL` variable's uniform stream and the row stream identical, with the conditional samples not compared, since only the streams are guaranteed there (FR-018, R14); two patterns sharing one compiled function (FR-022); the working memory of the compiled conditional `logpdf` the same at (n_pad, M) = (2¹², 2¹⁰) and (2¹⁶, 2¹⁴), and of the compiled conditional `cdf` and `ppf` the same at M = 2¹⁰ and 2¹⁴ query rows for one n_pad, and at n_pad = 2¹⁶ at most 4 times its size at 2¹² (FR-015, measured as in T021); `jax.eval_shape` on `condition()` succeeds
- [X] T044 [US3] Add the tail and boundary tests of R19 to `tests/unit/copula/test_empirical_beta_conditional.py`: an `EQUAL` value exactly on a bound rejected with the same error as a value outside, and the same bound accepted as an `INTERVAL` end; a partly overlapping interval matching its clipped version, with `lower`/`upper` stored as given; lower ≥ upper and an interval entirely outside the support rejected; a deep-tail `EQUAL` value accepted; under upper-tail and lower-tail intervals with interval probability from 1e-2 down to 1e-12, `ppf` at p ∈ {0.001, 0.01, 0.5, 0.9, 0.99, 0.999} within a relative 1e-8 and `cdf` within 1e-10 of T042 (FR-023); at p = 1e-6 and 1 − 1e-6 under the 1e-12 intervals, `ppf` finite, inside the interval and non-decreasing in p, with no 1e-8 check; between 1e-12 and 1e-300, samples inside every interval, finite densities, and CDFs in [0, 1] and non-decreasing; below 1e-300 rejected; a `modes` value that isn't one of the three `ConditionMode` values rejected too; `modes`, `lower` or `upper` of a shape other than (d,) or (K, d) raising `ValueError` when traced; every rejection of a value a `ValueError` on a direct call and a checkify error under `jax.jit` and `jax.vmap`, never a returned scenario (FR-025)
- [X] T045 [US3] Add batch-of-conditions tests to `tests/unit/copula/test_empirical_beta_conditional.py`: `condition` with (K, d) arrays returns leaves with a leading K axis, and each slice, used through `jax.vmap`, matches the K conditions taken one at a time (FR-022)
- [X] T046 [P] [US3] Add conditional cases to `tests/unit/copula/test_serialization.py`: identical outputs after a round trip; ±∞ written as `null` and NaN never written; `lower`/`upper` saved as given, not clipped; cached leaves absent from the file and recomputed on load; `ConditionalMetalogCopula.loads` dispatching on `parent.family`; a file edited to hold an `EQUAL` value on a bound or outside the support, an empty interval, a mode that isn't a `ConditionMode` value, or interval conditions with probability below 1e-300 fails to load with the error `condition` raises (FR-026); a scenario's outputs that match, within the tolerances table, after patching `_RankPadding.MIN_ROWS` and `_RankLattice.WINDOW` before loading, since its cached leaves are recomputed from the current Enums (FR-028; not bit-for-bit, R22); `dumps` on a batched scenario raises `ValueError`
- [X] T047 [P] [US3] Add to `tests/property/test_copula_properties.py`: conditional samples satisfy their conditions (SC-004); a scenario with every mode `FREE`, or with whole-line intervals, matches the unconditional model; a batch of conditions matches the conditions taken one at a time
- [X] T048 [P] [US3] Add quickstart.md scenarios 4 (scenario part), 5 (empirical beta part) and 6 to `tests/integration/test_copula.py`, with scenario 5's mixed condition (`EQUAL`, `INTERVAL` and `FREE`) run on each of the four boundedness types in turn, as the conditioned variable and as the queried one, against the T042 reference (SC-002)

### Implementation for User Story 3

- [X] T049 [US3] Implement the abstract `ConditionalMetalogCopula` in `metalog_jax/copula/base.py` with fields `data-model.md` `ConditionalMetalogCopula.parent`, `ConditionalMetalogCopula.modes`, `ConditionalMetalogCopula.lower` and `ConditionalMetalogCopula.upper`, and `MetalogCopula.condition(modes, lower, upper)` taking lists, NumPy or JAX arrays of shape (d,) or (K, d) and dispatching to the family, the (K, d) case as a `jax.vmap` of the single-condition path. Put the shared checks of data-model.md § Validation in one function that `condition` and `loads` (T053) both call: `EQUAL` values compared with the marginal's bounds on the value scale (R7), `INTERVAL` lower < upper and overlapping the support, and every mode one of the three `ConditionMode` values, through `assert_condition`. `modes`, `lower` or `upper` of a shape other than (d,) or (K, d) raise `ValueError` when traced. Docs: contracts/python-api.md § ConditionalMetalogCopula; the memory of a batch of K conditions (R21)
- [X] T050 [US3] Implement `EmpiricalBetaConditionalMetalogCopula` construction in `metalog_jax/copula/empirical_beta.py`, computing the cached leaves `data-model.md` `EmpiricalBetaConditionalMetalogCopula.log_weights`, `EmpiricalBetaConditionalMetalogCopula.log_normalizer`, `EmpiricalBetaConditionalMetalogCopula.log_interval_probability`, `EmpiricalBetaConditionalMetalogCopula.lower_logit`, `EmpiricalBetaConditionalMetalogCopula.upper_logit` and `EmpiricalBetaConditionalMetalogCopula.lattice_weights` per R7 and R21: `EQUAL` terms from the T031 kernel restricted to `EQUAL` columns, interval masses from one T029 chain per bound, taken on the small side and differenced in log space; reject through `assert_condition` when `log_interval_probability` < `_Floors.LOG_INTERVAL_PROBABILITY` and an `INTERVAL` mode is present. Docs: `References:` (Segers, Sibuya & Tsukahara 2017); the accuracy statement of FR-023, including the range of p and best-effort below 1e-12
- [X] T051 [US3] Implement the conditional `rvs` (a categorical row draw over the cumulative weights from the row stream; `FREE` by `betaincinv`; `INTERVAL` by the exact truncated beta on the small side; `EQUAL` repeating its value and drawing nothing) and `logpdf`/`pdf` (−∞ outside the conditioned support) in `metalog_jax/copula/empirical_beta.py`, with all-`EQUAL` and all-`FREE` handled by the masks, not special cases (R7). The conditional density reuses the T031 tiling, `_Blocks.QUERY` × `_Blocks.ROW` with an online logsumexp across row tiles and the queries padded to whole tiles, so its working memory grows with neither the query count nor n (FR-015). Docs: that only the uniform streams, not the samples, are guaranteed under a reordering of the variables (R14)
- [X] T052 [US3] Implement the conditional per-dimension `cdf` and `ppf` in `metalog_jax/copula/empirical_beta.py` (R7, R21): G_k from the stored cumulative weight below the window plus the windowed chain; `ppf` by a bracketed Newton solve on logit(u) with `_ConditionalPpf.NEWTON_STEPS` steps and a bisection step whenever Newton leaves the bracket, its logit kept inside ±logit(`_UniformClamp.EPS`), widened to take in the interval for an `INTERVAL` column (R20), and mapped through the marginal's `_ppf_logit`; `EQUAL` columns a step at the value and the value itself. Docs: the `ppf` docstring states the range of p the 1e-8 covers (0.001 to 0.999), and that outside it the result stays valid and accuracy is best-effort (FR-023)
- [X] T053 [US3] Implement conditional `dumps`/`loads`/`save`/`load` in `metalog_jax/copula/base.py` per contracts/json-format.md § Conditioned scenario and § Loading rules: the bounds as given with ±∞ as `null`; cached leaves recomputed on load; the conditions validated again by the T049 function and the family's own rules; `ValueError` from `dumps` on a batched scenario. Docs: a round-trip doctest
- [X] T054 [P] [US3] Add to the copula phase (both plans, the `run.py` handler and the `measure.py` kind, with their `tests/gpu_benchmark/test_run.py` cases; R18): empirical beta `condition` (setup), conditional `rvs` of 10,000, and conditional `ppf` on a (1,000, d) array, under one `EQUAL`, one `INTERVAL` above the variable's 90th percentile, and the rest `FREE`
- [X] T055 [US3] Run `benchmarks/cpu/run.sh` on `development` and on the branch for PR 3; record the hardware and both sets of numbers in the PR body, never in commits; apply the SC-008 rule to the existing phases; check `condition`, conditional `rvs` and conditional `ppf` against SC-011. If the conditional `ppf` misses 10 s at n = 100,000 and d = 20, apply the R7 mitigations in order in `metalog_jax/copula/empirical_beta.py` and `metalog_jax/copula/_lattice.py`, and measure again. If it still misses, stop and take the criterion back to the spec; don't make the measurement easier
- [X] T056 [US3] Run `make ci` once at the repository root for PR 3 and fix every failure

**Checkpoint**: User Stories 1–3 work. PR 3 is ready to merge only when T056's `make ci` passes.

---

## Phase 6: User Story 4 - Model joint extremes with a Student-t copula (Priority: P4)

**Goal**: the Student-t family: fitting (tau-b → ρ, Higham, ν), density, sampling, `EQUAL` conditioning, serialization (PR 4), and the joint CDF with its error estimate (PR 5).

**Independent Test**: fit to `scipy.stats.multivariate_t` samples; ρ and ν approach the truth; densities and `EQUAL` conditionals match the references; the CDF is within 1e-4 of the reference for d ≤ 20; an `INTERVAL` condition fails with the documented error.

### Tests for User Story 4, PR 4 (write first; they must fail)

- [X] T057 [US4] Starting PR 4 per the PR mapping: add to `tests/unit/copula/reference.py`: a NumPy Higham (2002) nearest-correlation projection, the Dunnett & Sobel (1954) d = 2 integer-ν CDF, and the index-sliced t conditional (Kotz & Nadarajah 2004, §1.11)
- [X] T058 [US4] Write `tests/unit/copula/test_student_t.py` for the fit, density and sampling: ρ = sin(π·τ_b/2); a positive-definite estimate left alone (`projected` False); a non-PD input repaired to match the Higham reference (`projected` True); the profile likelihood recovering a known ν at n = 5,000 (`df_method` `PROFILE_LIKELIHOOD`), and matching a per-cell evaluation of the same grid, with the same chosen ν; a fixed `df` (`FIXED`); `copula_logpdf` and `logpdf` against `scipy.stats.multivariate_t` with t marginals; density > 0 and log density finite inside the support (FR-014); the working memory of the compiled `copula_logpdf` and `logpdf` the same at M = 2¹⁰ and 2¹⁴ query points (FR-015, measured as in T021); `rvs` margins by KS, τ against (2/π)·arcsin ρ, and the tail-dependence λ closed form; the Student-t rows of the Raises table (`row_stream_id` given for `STUDENT_T`, `df` ≤ 0); a constant column rejected for `STUDENT_T` with the column named, with a fitted and with a supplied marginal, as an error and never a NaN correlation (FR-010, R13); until T077, `cdf`, `copula_cdf` and the two `*_with_error` methods raise `NotImplementedError` (T074 replaces this case); the T022 case for `STUDENT_T` is removed. **Transforms:** every joint method is identical eagerly and under `jax.jit`, and works under `jax.vmap`; `checkify.checkify(jax.jit(fit_copula, static_argnames=("family",)))` and `jax.vmap(fit_copula)` over the data match eager fits (R16); `jax.eval_shape` on model construction succeeds
- [X] T059 [P] [US4] Write `tests/unit/copula/test_student_t_conditional.py`: `EQUAL` conditionals (location, scale, df, per-dimension `cdf`/`ppf`, `logpdf`, `rvs`) against the T057 reference; all `EQUAL` and all `FREE`; an `EQUAL` value on a bound or outside the support rejected; any `INTERVAL` mode, whatever its bounds, failing with a message pointing to the empirical beta family, as `ValueError` directly and a checkify error under transforms; a (K, d) batch matching the conditions one at a time; the working memory of the compiled conditional `logpdf`, `cdf` and `ppf` the same at M = 2¹⁰ and 2¹⁴ query rows (FR-015, measured as in T021); one compiled function for every mask
- [X] T060 [P] [US4] Add Student-t cases to `tests/unit/copula/test_serialization.py`: `correlation`, `df`, `df_method` and `projected` round-tripped with identical outputs; the Cholesky factor absent from the file and recomputed; a non-PD `correlation` or a `df` ≤ 0 in a file rejected on load; bad variable IDs rejected on load; t scenarios round-tripped, and a file holding an `INTERVAL` mode rejected; a t model and a t scenario that still load, with outputs that match within the tolerances table, after patching `_Higham.ITERATIONS`, `_DfGrid.VALUES` and `_Blocks.QUERY` before loading, and that still load after `_Floors.EIGENVALUE` is patched lower, the only way it may move (FR-028)
- [X] T061 [P] [US4] Add the Student-t family to `tests/property/test_copula_properties.py` (the Sklar invariants, and self-fit recovery of ρ and ν), extending `tests/property/strategies.py` with the family drawn from a fixed list
- [X] T062 [P] [US4] Add to `tests/integration/test_copula.py` the R19 matrix for Student-t (4 boundedness types × Feasible, OLS and Lasso × both term orders × d ∈ {2, 4} × independent, +0.8 and −0.6 dependence) plus the Student-t parts of quickstart.md scenarios 2 (density), 4 and 5, with an `EQUAL` condition run on each of the four boundedness types in turn, as the conditioned variable and as the queried one, against the T057 reference (SC-002)
- [X] T063 [P] [US4] Add Student-t stream tests to `tests/unit/copula/test_sampling.py`: each variable draws from the stream keyed by its ID, the same stream an empirical beta model of the same IDs uses; refitting with the columns reordered leaves every uniform stream identical, for the joint model and for an `EQUAL`-conditioned scenario (the samples may differ, and aren't compared)

### Implementation for User Story 4, PR 4

- [X] T064 [US4] Implement `StudentTMetalogCopula` in `metalog_jax/copula/student_t.py` with fields `data-model.md` `StudentTMetalogCopula.correlation`, `StudentTMetalogCopula.cholesky`, `StudentTMetalogCopula.df`, `StudentTMetalogCopula.df_method` and `StudentTMetalogCopula.projected`, the invariants of data-model.md § StudentTMetalogCopula, and the properties in contracts/python-api.md. Until T077, its `cdf`, `copula_cdf`, `cdf_with_error` and `copula_cdf_with_error` raise `NotImplementedError`. Docs: `References:` (Demarta & McNeil 2005)
- [X] T065 [US4] Implement the correlation estimate in `metalog_jax/copula/student_t.py` (R8): ρ = sin(π·τ_b/2) from `_ranks.py`; the PD check (`eigh` against `_Floors.EIGENVALUE`, confirmed by Cholesky); Higham projection with Dykstra's correction for `_Higham.ITERATIONS` steps under `lax.cond`, setting `projected`. Docs: `References:` (Lindskog, McNeil & Schmock 2003; Higham 2002)
- [X] T066 [US4] Implement the ν profile likelihood in `metalog_jax/copula/student_t.py` (R9): over `_DfGrid.VALUES`, vmapped, on masked pseudo-observations R/(n + 1), with one t quantile per rank-lattice point (half the lattice, mirrored) gathered to the cells, and ν̂ by argmax. Docs: `References:` (Demarta & McNeil 2005)
- [X] T067 [US4] Extend `fit_copula` in `metalog_jax/copula/fit.py` for `CopulaFamily.STUDENT_T`: tau-b for all pairs, the `df` argument (fixed or `None`, setting `data-model.md` `StudentTMetalogCopula.df_method`), `DependenceEstimator.KENDALL_TAU_B`, and the Student-t Raises rows, keeping `jax.jit`/`jax.vmap` support (R16), and removing T034's `NotImplementedError` for the family. Docs: `References:` (Demarta & McNeil 2005; Knight 1966) added to `fit_copula`, and a Student-t doctest
- [X] T068 [US4] Implement the copula density kernel (log space, Cholesky solves, never an inverse; queries run through fixed-size `_Blocks.QUERY` tiles padded to a whole tile, so working memory doesn't grow with the number of points, FR-015) and the sampling kernel (the sequential exact construction of R10, through the T028 provider, with the copula uniform passed to the marginal as a logit) in `metalog_jax/copula/student_t.py`. Docs: `References:` (Demarta & McNeil 2005; Kotz & Nadarajah 2004); the `rvs` docstring says that reordering the variables keeps the uniform streams and may change the samples (FR-018)
- [X] T069 [US4] Implement `StudentTConditionalMetalogCopula` in `metalog_jax/copula/student_t.py` with the cached leaves `data-model.md` `StudentTConditionalMetalogCopula.location`, `StudentTConditionalMetalogCopula.scale_cholesky` and `StudentTConditionalMetalogCopula.df` from masked Schur complements (R11), its `rvs`, `logpdf`/`pdf`, `cdf` and `ppf` (the evaluators run through the same fixed-size `_Blocks.QUERY` tiles as T068, FR-015), and rejection of any `INTERVAL` mode through `assert_condition`, at `condition()` and at load. Docs: `References:` (Kotz & Nadarajah 2004, §1.11)
- [X] T070 [US4] Implement the `STUDENT_T` `parameters` block in `metalog_jax/copula/student_t.py` per contracts/json-format.md: on load, recompute the Cholesky factor, re-verify positive definiteness, and check `data-model.md` `StudentTMetalogCopula.df` is inside its domain, each through `assert_condition`. The positive-definiteness check at load is the fit's check, against `_Floors.EIGENVALUE`. Docs: a round-trip doctest; that the floor can only go down, so a saved model loads in later releases (FR-028)
- [ ] T111 [US4] Add the `automodule` entry for `metalog_jax.copula.student_t` to the "Copulas" section of `docs/source/api/modules.rst` (Principle VII)
- [X] T071 [US4] Add the Student-t fit, `rvs`, `logpdf`, `condition`, conditional `rvs` and conditional `ppf` (one `EQUAL`, the rest `FREE`) to the copula phase (both plans, the `run.py` handler and the `measure.py` kind, with their `tests/gpu_benchmark/test_run.py` cases), then run `benchmarks/cpu/run.sh` on `development` and on the branch for PR 4 and record the hardware and both sets of numbers in the PR body, never in commits; apply the SC-008 rule to the existing phases; check all six Student-t lines against SC-011 (≤ 10 s each at n = 100,000 and d = 20). If the t fit misses, apply the R9 mitigations in order in `metalog_jax/copula/student_t.py` and `metalog_jax/copula/_special.py`, and measure again. If any line still misses, stop and take the criterion back to the spec; don't make the measurement easier
- [X] T072 [US4] Run `make ci` once at the repository root for PR 4 and fix every failure

**Checkpoint**: PR 4 is ready to merge only when T072's `make ci` passes.

### Tests for User Story 4, PR 5 (write first; they must fail)

- [ ] T073 [US4] Starting PR 5 per the PR mapping: add `mvt_cdf` tests to `tests/unit/copula/test_special.py` (R12 § Reference): the Dunnett–Sobel closed form at d = 2; `scipy.stats.multivariate_t(...).cdf` with raised `maxpts` and `abseps=1e-6` for d ∈ {2, 3, 5, 10, 20}, |ρ| ≤ 0.95 and ν ∈ {2, 4, 10, 50}, within 1e-4 (the tolerance comment notes the reference's own error); the comonotone limit; identical results on repeated calls
- [ ] T074 [US4] Add CDF tests to `tests/unit/copula/test_student_t.py`, replacing T058's `NotImplementedError` case: `cdf` and `copula_cdf` within 1e-4 of the reference for 2 ≤ d ≤ 20; `cdf_with_error` and `copula_cdf_with_error` returning `p` identical to `cdf`/`copula_cdf`, `err ≤ 1e-4`, and the reference inside the bound (FR-024, FR-024a); a point evaluated alone identical to the same point inside a batch; at d = 25 the result finite, in [0, 1], identical on a second call, with an error estimate returned, and no 1e-4 check; the working memory of the compiled `cdf` the same at M = 2⁶ and 2¹⁰ query points (FR-015, measured as in T021)

### Implementation for User Story 4, PR 5

- [ ] T075 [US4] Implement `mvt_cdf` in `metalog_jax/copula/_special.py` (R12): χ_ν radial variates through `gammaincinv`, Genz separation of variables with variable reordering, a Richtmyer lattice with antithetic pairs and generators for any d, shifts from `_MvtCdf.SHIFT_SEED`, returning p and `_MvtCdf.ERROR_MULTIPLIER` × the standard error. Docs: `References:` (Genz 1992; Genz & Bretz 2002, 2009; Richtmyer 1951)
- [ ] T076 [US4] Size `_MvtCdf.POINTS` and `_MvtCdf.SHIFTS` in `metalog_jax/copula/enums.py` with a sweep over the T073 grid, so both the error estimate and the error against scipy are ≤ 1e-4; document the chosen values and the sweep in the Enum's docstring. The chosen values must stay distinct from each other, from `SHIFT_SEED` and from `ERROR_MULTIPLIER` (so neither may be 3), or `@unique` fails at import
- [ ] T077 [US4] Implement `cdf`, `copula_cdf`, `cdf_with_error` and `copula_cdf_with_error` in `metalog_jax/copula/student_t.py` on top of `mvt_cdf` (b_j = t_ν⁻¹(u_j)), with queries run through fixed-size `_Blocks.CDF_QUERY` tiles padded to a whole tile, so a point alone is identical to the same point in a batch (R22), removing T064's `NotImplementedError`. Docs: `References:` (Genz & Bretz 2009); the `cdf` docstring states 1e-4 for 2 ≤ d ≤ 20, best-effort above, and points to `cdf_with_error` (FR-024)
- [ ] T078 [US4] Add the t `cdf` at 1,000 points, and `cdf_with_error` to confirm the 1e-4, to the copula phase (both plans, the `run.py` handler and the `measure.py` kind, with their `tests/gpu_benchmark/test_run.py` cases); run `benchmarks/cpu/run.sh` on `development` and on the branch for PR 5 and record the hardware and both sets of numbers in the PR body, never in commits; apply the SC-008 rule to the existing phases. If the t CDF misses SC-011 at d = 20, apply the R12 mitigations in `metalog_jax/copula/_special.py`, measure again, and record the measured trade-off in the PR. If it still misses, stop and take the criterion back to the spec; don't make the measurement easier
- [ ] T079 [US4] Run `make ci` once at the repository root for PR 5 and fix every failure

**Checkpoint**: User Stories 1–4 work. PR 5 is ready to merge only when T079's `make ci` passes.

---

## Phase 7: User Story 5 - Reproducible scenarios with the HDR generator (Priority: P5)

**Goal**: HDR sampling for both families, joint and conditional, keyed by variable ID, and sampling batched over seeds and HDR coordinates.

**Independent Test**: quickstart.md scenario 7: HDR sampling twice gives identical draws; adding variable 400 leaves the streams of 101, 205 and 330 unchanged; HDR and jax.random given identical uniforms give identical samples; reordering permutes empirical beta sample columns.

### Tests for User Story 5 (write first; they must fail)

- [ ] T080 [US5] Starting PR 6 per the PR mapping: add HDR tests to `tests/unit/copula/test_sampling.py`, replacing T020's `NotImplementedError` case: variable j uses HDR `variable = variable_ids[j]` and draw i uses trial `trial + i`; the empirical beta row choice uses `row_stream_id`; identical draws on repeat; the uniform streams of IDs 101, 205 and 330 identical when ID 400 is added; identical samples from HDR and jax.random given identical uniforms, for both families, joint and conditional (FR-017); conditional sampling keys non-`EQUAL` variables by ID, and an `EQUAL` variable draws nothing; an empirical beta model and a t model of the same IDs draw from the same streams; with the columns reordered, empirical beta `rvs` under HDR identical with the columns permuted, and a conditioned scenario's uniform streams identical for both families, with its samples not compared (FR-018)
- [ ] T081 [US5] Add seed-batch tests to `tests/unit/copula/test_sampling.py` (FR-016, R22): `jax.vmap` of `rvs` and `copula_rvs` over a batch of seeds, and over the HDR `trial` and the other HDR coordinates, with `size` static, is identical to sampling each alone, for both families
- [ ] T082 [P] [US5] Add to `tests/property/test_copula_properties.py` (R19): each variable's uniform stream is unchanged when another variable is added; reordering the variables permutes an empirical beta model's sample columns bit for bit, and leaves both families' uniform streams unchanged
- [ ] T083 [P] [US5] Add quickstart.md scenario 7 to `tests/integration/test_copula.py`

### Implementation for User Story 5

- [ ] T084 [US5] Extend the T028 uniform provider in `metalog_jax/copula/base.py` with HDR: `_hdr_uniforms(prng_params.replace(variable=id), size)`, clamped by `_UniformClamp.EPS`, dispatching on the type of `MetalogRandomVariableParameters.prng_params`, with the HDR coordinates leaves, and removing T028's `NotImplementedError`. Docs: an HDR doctest
- [ ] T085 [US5] Confirm every `rvs` and `copula_rvs` in `metalog_jax/copula/empirical_beta.py` and `metalog_jax/copula/student_t.py`, joint and conditional, draws only through the provider and passes T081; route any that don't (a reduction that breaks seed-batch equality goes through a fixed-size tile, R22). Update their docstrings and doctests to show both PRNGs and the stream rules of contracts/python-api.md § Sampling streams

- [ ] T086 [US5] Run `benchmarks/cpu/run.sh` on `development` and on the branch for PR 6, because sampling changed; record the hardware and both sets of numbers in the PR body, never in commits; apply the SC-008 rule to the existing phases; check `rvs` and conditional `rvs` for both families against SC-011 again
- [ ] T087 [US5] Run `make ci` once at the repository root for PR 6 and fix every failure

**Checkpoint**: User Stories 1–5 work. PR 6 is ready to merge only when T087's `make ci` passes.

---

## Phase 8: User Story 6 - Fit many datasets at once (Priority: P6)

**Goal**: `fit_copula` on (B, n, d) for both families, conditions on batched models, and no recompilation of the copula's own kernels inside a row-count band.

**Independent Test**: quickstart.md scenario 8: each slice of a batched fit has the same ranks, ρ and ν as an individual fit, marginal coefficients within 1e-7; n = 1,010 after n = 1,000 compiles nothing new in the copula's own kernels (each column's marginal quantile step compiles once per distinct n, the exception recorded in plan.md § Complexity Tracking); a batched model takes one shared condition or one per fit.

### Tests for User Story 6 (write first; they must fail)

- [ ] T088 [US6] Starting PR 7 per the PR mapping: add batch tests to `tests/unit/copula/test_fit.py` for both families on (8, 1000, 3), replacing T022's `NotImplementedError` case for 3-D data: ranks, ρ and ν identical to individual fits; marginal coefficients within 1e-7 of the largest coefficient (comment: the Feasible solver's tolerance across batch sizes); pre-fitted marginals broadcast across B; leaves with a leading B axis; the (B, n, d) path matching `jax.vmap(fit_copula)` over the data; `jax.vmap` of `logpdf`/`rvs` over the batched model matching per-slice results; no new compilation of copula kernels for n = 1,010 after n = 1,000, nor for new data values, IDs or seeds (`jax.log_compiles`; SC-007, FR-012), while the marginal quantile step does compile for the new n, which the test's comment says is the recorded exception; a batch in which one dataset holds a non-finite value, holds a constant column, lies outside a supplied marginal's support, or gives an uncertified marginal raising the error the single fit raises, with no model returned (FR-011); `dumps` on a batched model raising `ValueError`
- [ ] T089 [P] [US6] Add batched-model cases to `tests/unit/copula/test_empirical_beta_conditional.py`: `condition` on a model of B fits accepts (d,), shared by every fit, and (B, d), one per fit; each slice matches conditioning that fit on that condition alone, within the FR-011 tolerances; `dumps` on the batched scenario raises `ValueError`
- [ ] T090 [P] [US6] Add the same batched-model cases, with `EQUAL` and `FREE` modes, to `tests/unit/copula/test_student_t_conditional.py`
- [ ] T091 [P] [US6] Add quickstart.md scenario 8 to `tests/integration/test_copula.py`

### Implementation for User Story 6

- [ ] T092 [US6] Implement the (B, n, d) path of `fit_copula` in `metalog_jax/copula/fit.py` as a `jax.vmap` of the 2-D path, removing T034's `NotImplementedError` for 3-D data: vmapped ranks, padding, tau-b, Higham and ν grid; marginal fits through the existing batched paths, as `fit_grid` does; certification where the existing fit runs it (R16). The batch is all or nothing: after the vmapped fits, one `assert_condition` over every dataset's checks and certificates raises the single fit's error if any dataset fails, and no partly valid batch is returned (FR-011, Principle II). Docs: a batched doctest in `fit_copula`, the all-or-nothing rule, and the batch-equality statement of contracts/python-api.md § Fitting
- [ ] T093 [US6] Extend `MetalogCopula.condition` in `metalog_jax/copula/base.py` to a batched model of B fits: (d,) arrays shared by every fit, or (B, d) arrays, one per fit (R7, R16). Docs: the accepted shapes, and that methods of a batched model or scenario are called through `jax.vmap`
- [ ] T094 [US6] State which arguments may compile anew, and which never do (the whole list of FR-012, which includes the number K of conditions in a batch, the random source and each column's marginal entry kind), including that a new row count compiles each fitted column's marginal quantile step and nothing in the copula's own kernels, in the docstrings of `metalog_jax/copula/fit.py`, `metalog_jax/copula/base.py`, `metalog_jax/copula/empirical_beta.py` and `metalog_jax/copula/student_t.py`, following contracts/python-api.md § Fitting (Compilation)
- [ ] T095 [P] [US6] Add one batched fit (B > 1) per family to the copula phase in both plans (`benchmarks/cpu/plan.json` and `benchmarks/gpu/plan.json`, which has held the phase since T035), with its `run.py`, `measure.py` and `tests/gpu_benchmark/test_run.py` changes, reported with no limit (R18). Don't build or run the GPU image locally
- [ ] T096 [US6] Run `benchmarks/cpu/run.sh` on `development` and on the branch for PR 7; record the hardware and both sets of numbers in the PR body, never in commits; apply the SC-008 rule to the existing phases
- [ ] T097 [US6] Run `make ci` once at the repository root for PR 7 and fix every failure

**Checkpoint**: all user stories work on their own. PR 7 is ready to merge only when T097's `make ci` passes.

---

## Phase 9: Polish & Cross-Cutting Concerns (PR 8)

**Purpose**: the public API, docs and the 3.1.0 release.

- [ ] T098 Starting PR 8 per the PR mapping: populate `__all__` in `metalog_jax/copula/__init__.py` with everything in contracts/python-api.md (`fit_copula`, `MetalogCopula`, both families, `ConditionalMetalogCopula` and both subclasses, the four enums), update its module docstring's `Classes:`, `Functions:` and `See Also:` to match, and extend `tests/unit/copula/test_public_api.py` to assert the exact export list and that `import metalog_jax` still doesn't load the subpackage
- [ ] T099 [P] Check that `docs/source/api/modules.rst` has an `automodule` entry for every copula module, each added by the PR that created it (T109, T110, T111): `metalog_jax.copula`, `enums`, `base`, `empirical_beta`, `student_t` and `fit`, and the private helpers `_special`, `_ranks` and `_lattice`. Add any that's missing, and check that the `metalog_jax.copula` entry shows the names T098 exported
- [ ] T100 [P] Write `docs/source/copulas.ipynb` (fit, sample, evaluate, condition and save, for both families; SC-010), committed with its outputs, and add it to the toctree in `docs/source/index.rst`. `make notebooks` picks it up from the folder
- [ ] T101 [P] Write the marimo app `examples/copulas.py`, mirroring the notebook
- [ ] T102 [P] Add a "Copulas" section to `README.md`
- [ ] T103 [P] Update `CONTRIBUTING.md` (notebook count, `tests/unit/copula`, copula numerics, and the workflow rules the constitution's follow-up asks for the next time the file is edited: every branch tracks `origin/<same name>`; no AI co-author trailers in commits; agents push, open pull requests or create paid cloud resources only on the maintainer's go-ahead; each `tasks.md` task is checked off as soon as it's done; `make ci` passes before a change is reported done) and add a copula section to `.github/pull_request_template.md` (constitution follow-up TODOs)
- [ ] T104 Bump the version to 3.1.0 in `pyproject.toml` and `docs/source/conf.py`, then run `uv lock`
- [ ] T105 Run every scenario in `specs/001-metalog-copula/quickstart.md` § 2, the SC-011 measurement of § 3 (all seven operations, both families, at n = 100,000 and d = 20), and the SC-008 comparison of `benchmarks/cpu/run.sh` on `development` and the branch; record the hardware, the `--minutes` budget and the numbers in the PR body; apply the SC-008 5% rule measurement by measurement, re-running any measurement over it; and give the run a budget that reaches every SC-011 line, because a skipped line counts as not measured
- [ ] T106 Grep `metalog_jax/copula/`, `metalog_jax/base/core.py`, `tests/`, `benchmarks/`, `docs/`, `examples/` and `README.md` for issue references ("#N", "issue N") and remove any
- [ ] T108 Review `.specify/memory/constitution.md` against `Makefile` and `.github/workflows/`, as Governance requires at each minor release: every gate, threshold and command the constitution names matches what the Makefile and CI run. Record the result in the PR body. Fix a mismatch in the Makefile or CI in this PR; one that needs the constitution to change goes to its own amendment PR
- [ ] T107 Run `make ci` once at the repository root for PR 8 and fix every failure

**Checkpoint**: PR 8 is ready to merge only when T107's `make ci` passes.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: none.
- **Foundational (Phase 2)**: needs Setup. Blocks every story.
- **US1 (Phase 3)**: needs Foundational. Every later story builds on its `fit_copula` and base plumbing.
- **US2 (Phase 4)**: needs US1.
- **US3 (Phase 5)**: needs US1. Its conditional serialization (T046, T053) needs US2.
- **US4 (Phase 6)**: needs US1 and US2 (T060, T070). Its conditionals (T059, T069) need T049 from US3.
- **US5 (Phase 7)**: needs US1. Its Student-t and conditional cases need US3 and US4.
- **US6 (Phase 8)**: needs US1 and US3 (conditions on batched models). Its Student-t cases need US4.
- **Polish (Phase 9)**: needs every story.

### Within Each Story

- Tests first, and they fail before implementation.
- Model fields before methods; methods before `fit_copula` dispatch; serialization last.
- Tasks in the same file run in order. Cross off each task in this file as soon as it's done, before starting the next.
- Each PR ends with its benchmark run (where it touches fitting, sampling or density) and then one `make ci`.

### PR Mapping

| PR | Branch | Phases / tasks |
|---|---|---|
| 1 | `feature/copula-foundations` | Phases 1–2 (T001–T017, T109) |
| 2 | `feature/copula-empirical-beta` | US1, US2 (T018–T041, T110) |
| 3 | `feature/copula-eb-conditionals` | US3 (T042–T056) |
| 4 | `feature/copula-student-t` | US4 fit, density, sampling, conditionals, serialization (T057–T072, T111) |
| 5 | `feature/copula-t-cdf` | US4 joint CDF (T073–T079) |
| 6 | `feature/copula-hdr` | US5 (T080–T087) |
| 7 | `feature/copula-batching` | US6 (T088–T097) |
| 8 | `feature/copula-release` | Polish (T098–T108; T107's `make ci` runs last) |

**Starting each PR:** after the previous PR merges into `development`, run `git fetch origin`, then `git switch --no-track -c <branch> origin/development`, then set `branch.<branch>.remote` to `origin` and `branch.<branch>.merge` to `refs/heads/<branch>`. Never let a branch track `origin/development`. Pushing and opening the PR need the maintainer's go-ahead. Each PR holds one logical change: US5 and US6 are independent stories, so each has its own PR. US6 ships in PR 7, after both families exist, so the file order matches the PR order.

### Parallel Opportunities

- **Setup:** T003 and T004; T005 follows T003.
- **Foundational:** the tests T006, T007, T009 and T010; then T014 and T015 alongside T012–T013 once T011 is done.
- **US1:** after T018 opens PR 2, T019, T020, T022, T023 and T024 together; T029 alongside T026–T028; T035 alongside the implementation.
- **US2:** T036 and T037.
- **US3:** after T042 opens PR 3, T046, T047 and T048 alongside T043–T045; T054 alongside the implementation.
- **US4:** after T057 opens PR 4, T059–T063 alongside T058; PR 5 opens with T073, then T074.
- **US5:** T082 and T083 alongside T080–T081; T086 and T087 close PR 6.
- **US6:** after T088 opens PR 7, T089, T090 and T091 alongside it; T095 alongside the implementation.
- **Polish:** T099–T103.

---

## Parallel Example: User Story 1

```bash
# First, T018 opens PR 2 (branch per the PR mapping) and adds the reference:
Task: "Add the empirical beta reference to tests/unit/copula/reference.py"

# Then the other tests for User Story 1, together (different files):
Task: "Write tests/unit/copula/test_lattice.py"
Task: "Write stream tests in tests/unit/copula/test_sampling.py"
Task: "Write tests/unit/copula/test_fit.py for 2-D input"
Task: "Write tests/integration/test_copula.py for quickstart scenarios 1, 2 and 3"
Task: "Add copula strategies to tests/property/strategies.py"

# Then, alongside the base.py and empirical_beta.py implementation:
Task: "Implement metalog_jax/copula/_lattice.py"
Task: "Add a copula phase to the benchmark harness (both plans, run.py, measure.py, their tests)"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Phase 1: Setup.
2. Phase 2: Foundational (blocks every story).
3. Phase 3: User Story 1.
4. **Stop and validate**: quickstart.md scenarios 1–3 for empirical beta, and the SC-011 lines for the fit, `rvs`, `logpdf` and `cdf`.

### Incremental Delivery

Follow the PR mapping: each PR adds a story (or half of one, for US4) and keeps `__all__` empty until PR 8, so nothing is exported before the release. Each module's API reference entry arrives with the module (T109, T110, T111), as Principle VII requires. The exports, the user guide and the README wait for PR 8.

### Performance Risks

Three SC-011 lines are at risk (research.md R18), and each is measured in the PR that builds it: the empirical beta conditional `ppf` (T055), the Student-t ν grid (T071) and the Student-t CDF at d = 20 (T078). A missed line is fixed in the kernel or taken back to the spec, never by easing the measurement, and all three tasks end with that rule.

---

## Notes

- [P] tasks are in different files, with no dependency on unfinished tasks.
- [Story] labels trace each task to spec.md.
- No issue numbers in repo files, and no AI co-author trailer in commits.
- Tuning constants live in the `@unique` Enums of `metalog_jax/copula/enums.py`. Library code has no bare literals for them.
- Stop at any checkpoint to validate a story on its own.
