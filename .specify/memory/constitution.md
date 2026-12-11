<!--
Sync Impact Report
==================
Version change: 1.0.0 -> 1.0.1 (PATCH: clarifies wording; no principle added, removed or
  redefined)

Modified principles:
  IV. JAX-Native: jit, vmap and Bounded Compilation (title unchanged). The bullet "Compiled
  shapes MUST come from a fixed, documented set that the data cannot extend" now says what it
  limits: sizes that come from the data MUST be padded or bucketed into the set; sizes and
  choices the caller makes MAY compile anew, and the documentation MUST say which arguments do.

Added sections: none.
Removed sections: none.

Rationale: the principle already lists caller-chosen fields (`size`, `max_draws`, and the
  copula's dimension) as static, so they already select a compiled shape. The bullet did not
  say so, and specs/001-metalog-copula/spec.md FR-012 had to state the reading itself. A spec
  cannot settle what a principle means; the constitution now does.

Effect on open specs, plans and tasks:
  - specs/001-metalog-copula/spec.md FR-012: its sentence "This is the reading of the
    constitution's ... that this spec relies on" can now cite Principle IV. No requirement
    changes.
  - specs/001-metalog-copula/plan.md: the "Open point on Principle IV's wording" note in the
    Constitution Check is closed by this amendment and can say so.
  - plan.md Complexity Tracking: unchanged. The marginal quantile step compiles once per
    distinct row count, a size that comes from the data, so it stays a recorded exception to
    Principle IV and to the Performance gate.
  - tasks.md: no task changes. T094 already documents which arguments compile anew.

Templates: Spec Kit templates read this file at runtime; no template edits are needed.

Carried over from 1.0.0 (still open):

Existing code that predates a rule (track each as an issue; fix in its own refactor PR):
  - metalog_jax/regression/ols.py: least_squares solves the normal equations with
    jnp.linalg.inv(X.T @ X) (Principle III). Changing it is a numerical change.
  - metalog_jax/feasibility/engine.py and a_star.py: tuning settings are module constants
    (BISECTION_STEPS, UMAX, _EPSILON, _MAX_CUTS, _N_NEW, _MAX_ITER, _N_GRID), not @unique Enums
    (Principle VII).
  - 7 test files subclass unittest.TestCase, not absltest or parameterized (Principle VI).

Follow-up TODOs:
  - When metalog_jax.copula lands: enforce its own 95% branch and docstring coverage in the
    Makefile and quality-gate.yml; add a copula section to .github/pull_request_template.md;
    update CONTRIBUTING.md (notebook count, tests/unit/copula, copula numerics).
  - CONTRIBUTING.md does not yet state these workflow rules: branch upstream, no AI co-author
    trailers, agent go-ahead, tasks.md check-off, make ci before done. None conflicts with it;
    add them the next time CONTRIBUTING.md is edited.
  - Spec Kit templates read this file at runtime; no template edits are needed.

Deferred placeholders: none.
-->

# metalog-jax Constitution

metalog-jax is a JAX library for metalog distributions: OLS, Lasso and Feasible fits (the best
feasible fit of Baucells, Chrisman, Keelin and Xu 2025), feasibility certificates, batched grid
search and sampling on CPU and GPU. Its users are decision analysts working from expert-elicited
quantiles and researchers running batched Monte Carlo. `metalog_jax.copula` is a subpackage for
multivariate distributions whose marginals are metalog distributions and whose dependence is a
copula (Sklar's theorem). Rules that apply only to it say "In `metalog_jax.copula`"; every other
rule applies to the whole package, the copula included.

## Core Principles

### I. One Library: the Copula Is Part of metalog-jax

- `metalog_jax.copula` MUST live in `metalog_jax/copula/`, with its tests in the repository's
  existing layout and its API in the existing docs. It MUST pass the same Makefile targets and
  CI jobs as the rest of the package, with no separate configuration, thresholds or exemptions.
- Dependencies MUST point one way: `metalog_jax.copula` MAY import from the rest of
  `metalog_jax`, and no module outside `metalog_jax.copula` MAY import from it.
- Marginals MUST be the package's own metalog models, fitted by its own code. Marginal logic
  MUST NOT be duplicated in the copula. A change the copula needs in the marginal code MUST go
  into the module that owns it, with that module's tests. A refactor it needs MUST go in its
  own pull request.
- Adding the copula MUST be additive: no existing public name, default, accepted input type,
  result or saved JSON format may change because of it.
- The runtime dependencies MUST stay chex, flax, jax and plotly. Any special function or
  distribution the copula needs MUST come from `jax` or `jax.scipy`, or be implemented in the
  package and tested against an independent reference.
- Every modeling choice (copula family, dependence estimator, marginal fit method, term order)
  MUST be an explicit field selected by an Enum, stored on the model and serialized, never
  inferred silently. User-facing Enums MUST be `IntEnum` subclasses, such as `CustomIntEnum`, so
  they serialize by their integer value. Defaults MUST be `MetalogFitMethod.Feasible` and
  `DEFAULT_TERM_ORDER`, never a hardcoded `TermOrder` member.
- A new family or estimator MUST arrive with a cited source, a stated use case and tests against
  an independent reference (Principle III). Nothing is added speculatively.

Rationale: one set of rules and one source of truth for marginals; users of the marginal library
must not pay for the copula.

### II. Valid by Construction, Certified by Default (NON-NEGOTIABLE)

- A Feasible fit MUST be certified by `check_feasibility`. Every density the package returns
  MUST be strictly positive inside its support, and log densities MUST be finite there.
- Default fitting paths MUST raise rather than return an invalid or uncertified model. Batched
  paths MAY return invalid fits only if they mark them and model selection skips them, as
  `fit_grid` does.
- In `metalog_jax.copula`, a fitted joint model MUST carry its evidence: every marginal
  certified, and every copula parameter inside its family's domain.
- In `metalog_jax.copula`, correlation and shape matrices MUST be symmetric, have a unit
  diagonal and be positive definite, verified by a successful Cholesky factorization against a
  documented eigenvalue floor. An estimate that is not positive definite MUST be projected to
  the nearest correlation matrix by a cited algorithm (for example Higham 2002), and the result
  MUST report that it was projected.

Rationale: the library promises that a Feasible fit is always a valid distribution, and the joint
model must keep that promise.

### III. Numerical Correctness Against Independent References (NON-NEGOTIABLE)

- Every new numerical result MUST be checked against an independent reference: an equation or
  proposition in a cited paper, the reference implementation credited in `NOTICE`, a closed
  form, or an established implementation used only in tests (for example `scipy.stats`). In
  `metalog_jax.copula` the closed forms include Kendall's tau = (2/pi) arcsin(rho) and
  Spearman's rho = (6/pi) arcsin(rho/2) for the Gaussian copula, and each family's
  tail-dependence coefficients.
- float64 MUST hold end to end. `metalog_jax/__init__.py` enables `jax_enable_x64`; no other
  code MAY change JAX configuration or introduce float32 constants, casts or default dtypes.
- Likelihoods and products of densities, including every joint density, MUST be computed in log
  space.
- Linear systems MUST be solved through a factorization (Cholesky for symmetric
  positive-definite matrices), never by forming an explicit inverse. A pseudo-inverse is
  allowed only for a matrix that is rank-deficient by construction, with the reason in a
  comment.
- Uniforms MUST lie strictly inside (0, 1) before any quantile transform, kept there by a
  documented constant.
- Every test tolerance MUST be explained in a comment. A change that makes the same inputs give
  different outputs MUST be declared a numerical change in its pull request.
- Algorithms MUST cite their source in a docstring `References:` section (for example
  Keelin 2016; Baucells, Chrisman, Keelin and Xu 2025; Hubbard 2019; Sklar 1959; Nelsen 2006;
  Joe 2014; Higham 2002).

Rationale: people make decisions from these numbers, and agreement with an independent source is
the only evidence that counts.

### IV. JAX-Native: jit, vmap and Bounded Compilation

- Public numerical functions MUST work under `jax.jit` and `jax.vmap`. Grid search MUST vmap
  over datasets, L1 penalties and term counts; every function in `metalog_jax.feasibility` MUST
  work under both; `metalog_jax.copula` MUST vmap over datasets. Arguments that fix shapes or
  code paths MUST be static (`partial(jax.jit, static_argnames=...)`).
- Data containers MUST be immutable `flax.struct.dataclass` types, changed with `.replace()`.
  Fields that select a code path or an array shape (`boundedness`, `method`, `num_terms`,
  `term_order`, `size`, `max_draws`, and in the copula its dimension, family and estimator) MUST
  be `struct.field(pytree_node=False)`. Traced values (bounds, `alpha`, coefficients, copula
  parameters, seeds) MUST stay leaves. `__post_init__` MUST tolerate tracers, `None` and
  `ShapeDtypeStruct` field values.
- Code MUST NOT branch in Python on traced values or call `float()`, `bool()` or `.item()` on
  them. Checks on array values MUST use chex assertions or the helpers in `metalog_jax.utils`,
  such as `assert_condition` (`checkify` inside transforms), never a bare `assert`.
  `MetalogInputData` MUST be built with `MetalogInputData.from_values`.
- Code that builds or reads the metalog basis MUST handle both `TermOrder.METALOG_2` and
  `TermOrder.KEELIN_2016`, with `term_basis(num_terms, order)` as the one definition.
- Compiled shapes MUST come from a fixed, documented set that the data cannot extend. Batching
  that pads MUST bound its padding. This rule limits sizes that come from the data, such as a
  row count: they MUST be padded or bucketed into that set, so new data never compiles a new
  shape. Sizes and choices the caller makes (the number of query points, the sample size, the
  batch size, the dimension, and static fields such as `size` and `max_draws`) MAY compile anew,
  and the documentation MUST say which arguments do.
- Inputs that worked before MUST still work: Python lists and tuples, NumPy arrays and JAX
  arrays.

Rationale: batched throughput on CPU and GPU is why the library exists, and recompilation silently
erases it.

### V. Reproducible Randomness

- All randomness MUST come from `jax.random` keys or the HDR PRNG in `metalog_jax.utils`. The
  `random` module, NumPy's global RNG and hidden global state MUST NOT be used.
- The same model, seed, trial indices and backend MUST give identical draws. Seeds MUST be
  pytree leaves, so vmap over seeds works.
- In `metalog_jax.copula`, each variable's independent uniform stream MUST be keyed by a stable
  variable identifier (the HDR PRNG's variable, entity, time and agent coordinates, or
  `jax.random.fold_in` with that identifier), not by its position, so that adding, removing or
  reordering other variables leaves it unchanged.

Rationale: Monte Carlo models are audited and shared (SIPmath-style), and a draw that moves when
an unrelated variable is added is a bug.

### VI. Test-First, with Property-Based Invariants

- A bug fix MUST include a test that fails on `development` and passes with the fix. New
  behavior MUST land with its tests in the same pull request.
- Tests MUST cover all four boundedness types and every affected fit method (OLS, Lasso,
  Feasible), not only `UNBOUNDED`.
- In `metalog_jax.copula`, tests MUST also cover each supported family, both term orders,
  dimension 2 and at least one dimension above 2, and independence, strong positive dependence
  and negative dependence wherever the family admits it.
- Hypothesis property tests in `tests/property` MUST state invariants from the cited papers. In
  `metalog_jax.copula` they MUST include the Sklar invariants: copula samples have uniform
  margins; each margin of joint samples matches its metalog marginal (Kolmogorov-Smirnov); rank
  dependence is invariant under strictly increasing transforms of the margins; and fitting a
  model's own samples recovers its parameters within sampling error.
- Hypothesis profiles MUST be `ci` (50 examples, derandomized, the default), `dev` (20) and
  `nightly` (500). Strategies MUST live in `tests/property/strategies.py` and draw shapes and
  static fields from short fixed lists to bound compilation. A shrunk counterexample MUST be
  pinned with `@example`, plus a regression test in `tests/unit` or `tests/integration` when it
  is a real bug.
- `tests/unit` MUST mirror the package (`metalog_jax/copula` is mirrored by
  `tests/unit/copula`), alongside `tests/integration`, `tests/feasibility` and `tests/property`.
  Test classes MUST subclass `absltest.TestCase` or `parameterized.TestCase`, use
  `named_parameters` and `numpy.testing`, keep shared fixtures as class attributes, and have
  one-line docstrings.

Rationale: invariants catch what hand-picked examples miss, and derandomized CI keeps every
failure reproducible.

### VII. Stable, Documented Public API

- metalog-jax MUST follow semantic versioning: patch for fixes, minor for features (adding
  `metalog_jax.copula` is a minor release), major for breaking changes. Public names MUST be
  exported through their subpackage's `__init__.py` and `__all__`. Removing or changing a public
  name, an accepted input type, a default or the JSON format is a breaking change and MUST come
  with a migration path.
- Models MUST round-trip through `dumps()`/`loads()` and `save()`/`load()`. Joint models MUST
  store their marginals in the existing metalog JSON format. Files saved by earlier versions
  MUST still load.
- Every module MUST carry the line `# Copyright: Travis Jefferies 2026` and a module docstring;
  package modules MUST list their `Classes:`, `Functions:` and `See Also:`. Every module, class,
  method and function, private ones included and nested functions excepted, MUST have a
  Google-style docstring: an imperative summary line of 80 characters or fewer; `Args:`,
  `Returns:` and `Raises:` unless the signature makes a one-line docstring enough; types in
  signatures only (`chex.Array`, `chex.Numeric`, `chex.Scalar`); and `>>>` examples that
  doctest runs exactly as shown.
- Tuning constants in library code (bounds, clipping epsilons, eigenvalue floors, step sizes,
  iteration counts, grid sizes) MUST be members of a documented `@unique` Enum, read through
  `.value`. Literals MAY appear in tests, and textbook constants MAY appear in formulas.
- Repository files MUST NOT contain issue numbers. They MUST describe the behavior instead;
  issues are linked only from pull request descriptions.
- A new module MUST get an `automodule` entry in `docs/source/api/modules.rst`. The user-guide
  notebooks (committed with their outputs and run by `make notebooks`), the marimo apps in
  `examples/` that mirror them, and `README.md` MUST change together with the API.
  `metalog_jax.copula` MUST get its own notebook and matching marimo app.

Rationale: researchers cite and pin versions, and documentation that runs is documentation that
stays true.

## Engineering Standards and Quality Gates

- **Toolchain:** Python 3.11 or newer, with the CI matrix (3.11 to 3.14) read from the
  `pyproject.toml` classifiers; uv with a committed `uv.lock`, whose conflicts MUST be resolved
  by re-locking, never by hand-merging; and make.
- **Gates:** `make quality-gate` MUST pass before review, and `make ci` (install, quality-gate,
  build, docs, notebooks, lowest-deps) MUST pass before a change is reported done. The gates are:
  - ruff format and lint (`D` with the Google convention, `I`, `F`, `B`, `UP`, `RUF`) on
    `metalog_jax/` and `tests/`;
  - ty on `metalog_jax/`. Relaxing a rule or adding an ignore comment MUST be justified in
    writing in the pull request;
  - interrogate at 95% or more, and pydoclint (Google style);
  - xenon `--max-absolute B --max-modules A --max-average A`, and radon maintainability grade A
    for every file;
  - pytest branch coverage of 95% or more, the doctests, and the full suite at the lowest direct
    dependency versions on Python 3.11;
  - Sphinx with warnings as errors, and every docs notebook executing;
  - zizmor on the workflows, and the wheel and sdist building.
- **Copula thresholds:** `metalog_jax/copula` MUST meet the 95% branch coverage and 95%
  docstring coverage thresholds on its own, not only as part of the package total.
- **Security:** semgrep (registry rulesets plus `.semgrep.yml`) and bandit MUST pass. Code MUST
  NOT use `eval`, `exec`, pickle loads, `subprocess` with `shell=True` or `os.system`,
  `yaml.load` without a safe loader, MD5 or SHA-1, or the `random` module, and MUST NOT contain
  hardcoded secrets or leftover `breakpoint()` or `pdb` calls. A grype scan of the SBOM MUST
  find no critical vulnerabilities.
- **Dependencies:** a new runtime dependency MUST have a strong written reason and a license on
  the allow-list, checked by `make license-check`: MIT, BSD, Apache, PSF, ISC, Unlicense, Public
  Domain, CC0, Zlib, Historical Permission Notice and Disclaimer, Mozilla Public License,
  Academic Free License or 0BSD. Development tools MUST go in their dependency group, and
  reference implementations such as scipy MUST be test-only. Third-party code MAY be adapted only
  under a compatible license and MUST be credited in `NOTICE` with its author, source, license,
  where it is used and what changed.
- **Performance:** a change to fitting, feasibility, grid search, sampling or density evaluation
  MUST report before-and-after numbers from `benchmarks/cpu/run.sh` on `development` and on the
  branch, with the hardware; those results MUST stay out of commits. A warm-path slowdown or an
  unbounded number of compilations blocks the merge, and the copula MUST NOT slow the marginal
  library's existing paths. The real-world benchmark and its data tooling live in a separate
  repository. GPU benchmark images MUST be built by GitHub workflows, never locally.

## Development Workflow

- **Branches:** work MUST branch from `development`. Branch names SHOULD state their intent, for
  example `feature/<topic>` or `feat/<topic>`, `fix/issue-<number>-<topic>`, `perf/<topic>`,
  `docs/<topic>` or `deps/<topic>`. Every local branch MUST track `origin/<same name>`, never
  `origin/development`.
- **Merging and releases:** pull requests MUST target `development`, and only `development` MAY
  merge into `main` (the Main Source Check workflow). Every merge into `main` publishes to PyPI
  (trusted publishing) and deploys the docs. A release is a pull request from `development` to
  `main` that MUST bump the version in `pyproject.toml`, refresh `uv.lock`, pass `make ci` and
  list every included pull request with its release note.
- **Pull requests:** each pull request MUST hold one logical change, and refactors MUST go in
  their own. The pull request template MUST be filled in:
  - a summary with the problem, the approach, rejected alternatives and known limitations;
  - the type of change, including "Numerical change";
  - a test plan with the exact commands and environment;
  - a breaking-change statement and a release-note line (or `NONE`);
  - an AI assistance note.
- **Commits:** subjects MUST be imperative, stand on their own and carry a `feat:`, `fix:`,
  `perf:`, `docs:`, `refactor:`, `deps:` or `ci:` prefix; the body explains why. Commits MUST
  carry the author's message only, with no AI co-author trailers; AI use is disclosed in the
  pull request.
- **AI assistance:** AI-assisted work is welcome, but the author MUST be able to explain every
  line of the diff and MUST have checked the numerical results personally. Agents MUST NOT push,
  open pull requests or create paid cloud resources without the maintainer's explicit go-ahead.
- **Spec Kit tasks:** in a `tasks.md`, each task MUST be checked off as soon as it is done,
  before the next one starts.
- **Dependabot:** Dependabot opens weekly updates. The JAX stack (`jax`, `jaxlib`, `jax-*`,
  `flax`, `chex`, `optax`, `orbax-*`, `ml-dtypes`) gets its own pull request, because it can
  change numerical results, and waits 7 days after a release; security updates are not delayed.
  A tool upgrade's configuration changes MUST go in the same pull request as the upgrade.

## Governance

- This constitution supersedes other practice documents. `CONTRIBUTING.md`, the pull request
  template, the Makefile and CI MUST agree with it, and a conflict MUST be fixed in the same
  pull request that finds it.
- Rules bind new code. Existing code that predates a rule is not rewritten in unrelated pull
  requests: bringing it into line is a refactor in its own pull request, tracked by an issue, and
  is a numerical change if results move.
- Amendments MUST be pull requests to `development` that include the Sync Impact Report, the
  rationale and the effect on open specs, plans and tasks. Versioning: MAJOR removes or
  redefines a principle; MINOR adds a principle or section or materially expands one; PATCH
  clarifies wording.
- Compliance: the Constitution Check in `/speckit-plan` is a gate, `/speckit-analyze` treats
  any conflict as CRITICAL, and reviewers MUST check every pull request against Principles II
  and III first. A justified exception MUST be recorded in the plan's Complexity Tracking table,
  with the simpler alternative that was rejected. Thresholds MAY be tightened freely and MUST be
  loosened only by amendment.
- Runtime development guidance lives in `CONTRIBUTING.md`.
- At each minor or major release, the constitution MUST be reviewed against the Makefile and CI.

**Version**: 1.0.1 | **Ratified**: 2026-12-09 | **Last Amended**: 2026-12-10
