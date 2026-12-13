# Data Model: Copulas with Metalog Marginals

**Feature**: [spec.md](spec.md) · **Research**: [research.md](research.md) · **Revised**: 2026-12-10

All models are immutable `flax.struct.dataclass` pytrees. **Static** means `struct.field(pytree_node=False)`: it selects a code path or shape, and changing it compiles anew. **Leaf** means traced: it can be batched and vmapped. **Pytree** means an ordinary pytree node that holds other models: its structure is fixed, and its own static fields and leaves keep their kinds. Every batched leaf has a leading B axis.

## Public enums (`CustomIntEnum`, serialized by integer value)

| Enum | Members | Used by |
|---|---|---|
| `CopulaFamily` | `EMPIRICAL_BETA = 0`, `STUDENT_T = 1` | `fit_copula(family=...)`, model `family` |
| `DependenceEstimator` | `EMPIRICAL_RANKS = 0` (average ranks), `KENDALL_TAU_B = 1` (exact tau-b inverted to ρ) | model `estimator`. Each family has a fixed default and accepts only its own estimator. |
| `DegreesOfFreedomMethod` | `FIXED = 0`, `PROFILE_LIKELIHOOD = 1` | t model `df_method` |
| `ConditionMode` | `FREE = 0`, `EQUAL = 1`, `INTERVAL = 2` | `condition(modes=...)` |

The private tuning Enums are listed in [research.md](research.md#r17-tuning-enums-all-unique-documented-read-through-value).

## Marginal entry (input only)

A per-column entry to `fit_copula` is one of:

| Kind | Effect |
|---|---|
| `MetalogParameters` | The column is fitted with the existing `fit` from its data (default method `Feasible`, default term order) |
| `SPTMetalogParameters` | The column is fitted with the existing `fit_spt_metalog` from its data |
| Fitted `MetalogBase` (`Metalog` or `SPTMetalog`) | Used unchanged. The data must lie inside its support. |

A single entry broadcasts to all d columns. A sequence must have length d. Each column is fitted by its own call, never stacked with other columns, so a marginal doesn't depend on its column's position (research.md R14).

## `MetalogCopula` (abstract base)

| Field | Kind | Type / shape | Meaning |
|---|---|---|---|
| `marginals` | pytree | `tuple[MetalogBase, ...]`, length d | The fitted marginals. The tuple is a pytree node, never `pytree_node=False`: its length d is fixed, the marginals' own static fields (boundedness, method, num_terms, term_order) stay static, and their coefficients and bounds stay leaves, so they batch and vmap. |
| `dim` | static | `int` | d ≥ 2 |
| `family` | static | `CopulaFamily` | The family |
| `estimator` | static | `DependenceEstimator` | How the dependence was estimated |
| `variable_ids` | leaf | int64 `(d,)` | Stable stream IDs: distinct and non-negative. Given as a list, a tuple or an integer array. |

Derived (not stored): `copula_logpdf`, `copula_cdf`, `copula_rvs` (u-space), and their x-space versions `logpdf`, `pdf`, `cdf`, `rvs`.

**Invariants**:
- Every marginal passed the feasibility certificate. This is checked at fit and again at load.
- `len(marginals) == dim == variable_ids.shape[-1]`.
- `variable_ids` are distinct and non-negative. This is checked at fit and again at load, by one shared function, and fails with `ValueError` (research.md R14).
- No column of the fitted data was constant. This is checked at fit only, through `assert_condition` with `ValueError`, naming the column (FR-010, research.md R13).

## `EmpiricalBetaMetalogCopula(MetalogCopula)`

| Field | Kind | Type / shape | Meaning |
|---|---|---|---|
| `num_padded_rows` | static | `int` (a power of two, ≥ `_RankPadding.MIN_ROWS`) | Selects the compiled shape |
| `ranks` | leaf | float64 `(n_pad, d)` | Average ranks in [1, n]. Padded rows are 0. |
| `mask` | leaf | bool `(n_pad,)` | True for real rows |
| `num_rows` | leaf | int64 scalar | The true n. Traced, so a new n inside the same power of two doesn't recompile the copula's kernels. |
| `log_beta_norm` | leaf | float64 `(n_pad,)` | c_i = Σ_j betaln(R_ij, n+1−R_ij), precomputed. Padded rows are 0. |
| `lattice_log_norm` | leaf | float64 `(2·n_pad,)` | log a + betaln(a, n+1−a) at each point a = h/2 of the rank lattice, precomputed (research.md R21). Rebuilt at load, never serialized. |
| `row_stream_id` | leaf | int64 scalar | Stream ID for the sampling row choice. It's non-negative and distinct from `variable_ids`, checked at fit and again at load with them, and defaults to max(ids) + 1. |

**Invariants**:
- `mask.sum() == num_rows`.
- The real rows' ranks are average ranks of the data, so each column sums to n(n+1)/2, and each rank is finite and a multiple of ½ from 1 to n. The constructor checks both, so they hold at fit and again at load, with `ValueError` (FR-026).
- Real rows come first, and padded rows last, so a sampled row index below n is a real row.
- `row_stream_id` is non-negative and equals no variable ID. This is checked at fit and again at load, with `ValueError`.
- `family == EMPIRICAL_BETA` and `estimator == EMPIRICAL_RANKS`.

## `StudentTMetalogCopula(MetalogCopula)`

| Field | Kind | Type / shape | Meaning |
|---|---|---|---|
| `correlation` | leaf | float64 `(d, d)` | Symmetric, unit diagonal, positive definite (Cholesky against `_Floors.EIGENVALUE`, 1e-10). Checked at fit and again at load. The floor is documented behavior that can only go down (FR-028). |
| `cholesky` | leaf | float64 `(d, d)` | Lower Cholesky factor of `correlation`, cached |
| `df` | leaf | float64 scalar | ν > 0 |
| `df_method` | static | `DegreesOfFreedomMethod` | Fixed by the user, or estimated by profile likelihood |
| `projected` | leaf | bool scalar | True if Higham projection repaired the estimate |

**Invariants**: `family == STUDENT_T`, `estimator == KENDALL_TAU_B`, and ν is inside its domain (ν > 0).

## `ConditionalMetalogCopula` (abstract) and per-family subclasses

| Field | Kind | Type / shape | Meaning |
|---|---|---|---|
| `parent` | pytree | the family's `MetalogCopula` subclass | The conditioned model |
| `modes` | leaf | int `(d,)` of `ConditionMode` values | Mode per variable |
| `lower` | leaf | float64 `(d,)` | The value for `EQUAL`, the lower bound for `INTERVAL` (−∞ allowed), ignored for `FREE`. Stored as given, never clipped. |
| `upper` | leaf | float64 `(d,)` | The upper bound for `INTERVAL` (+∞ allowed), ignored otherwise. Stored as given. |

**Batches** (FR-022): `condition` takes `(d,)` or `(K, d)` arrays on one model, and `(d,)` (shared) or `(B, d)` (one per fit) on a batched model of B fits. A batched scenario's leaves carry the leading axis. Like a batched model, it's used through `jax.vmap` and can't be serialized.

Each family's subclass adds cached leaves. They're computed by `condition()`, recomputed on load, and never serialized.

**`EmpiricalBetaConditionalMetalogCopula`** cached leaves:

| Field | Kind | Type / shape | Meaning |
|---|---|---|---|
| `log_weights` | leaf | float64 `(n_pad,)` | Each row's log weight given the conditions: log(1/n), plus its `EQUAL` density terms, plus its log interval masses (research.md R7). It includes log(1/n), so with every mode `FREE` it's log(1/n) on the real rows and log Z is 0. Padded rows are −∞. |
| `log_normalizer` | leaf | float64 scalar | log Z, the logsumexp of `log_weights` |
| `log_interval_probability` | leaf | float64 scalar | log P of all `INTERVAL` conditions together, given the `EQUAL` conditions. 0 when no mode is `INTERVAL`. |
| `lower_logit` | leaf | float64 `(d,)` | Each `INTERVAL` variable's lower bound as a copula-scale logit. −∞ where the bound is at or below the support. Read only for `INTERVAL` variables. |
| `upper_logit` | leaf | float64 `(d,)` | Each `INTERVAL` variable's upper bound as a copula-scale logit. +∞ where the bound is at or above the support. Read only for `INTERVAL` variables. |
| `lattice_weights` | leaf | float64 `(d, 2·n_pad + 1)` | Each variable's cumulative conditional weight along its rank lattice, about 42 MB at n_pad = 131,072 and d = 20 (research.md R21). Variable k's weight of row i is exp(`log_weights`_i − log Z) without k's own interval mass, placed at the lattice index 2(R_ik − 1). Entry (k, j) is the total weight of the rows below index j: entry (k, 0) is 0, and the weight at index j is entry j + 1 minus entry j. For an `INTERVAL` variable the weights times the rows' masses on its interval sum to 1; for the other modes the weights sum to 1. |

**`StudentTConditionalMetalogCopula`** cached leaves:

| Field | Kind | Type / shape | Meaning |
|---|---|---|---|
| `location` | leaf | float64 `(d,)` | The conditional location on the free variables (research.md R11) |
| `scale_cholesky` | leaf | float64 `(d, d)` | The lower Cholesky factor of the masked conditional scale |
| `df` | leaf | float64 scalar | The conditional degrees of freedom, ν plus the number of `EQUAL` variables |

**Validation** (through `assert_condition`, at `condition()` time):
- `EQUAL` values must be strictly inside the marginal's support, which is open at each finite bound. A value outside it, or exactly on a bound, is rejected. The check compares the value with the marginal's bounds.
- `INTERVAL` needs lower < upper, overlapping the support. An interval that partly overlaps is clipped to the support silently, and `lower`/`upper` keep the values as given. A bound of the support is a valid interval end. An interval from −∞ to +∞ is allowed and behaves as `FREE` (empirical beta only: see the Student-t rule below).
- Empirical beta: if any `INTERVAL` mode is present, `log_interval_probability ≥ _Floors.LOG_INTERVAL_PROBABILITY` (log 1e-300). That's the probability of all interval conditions together, given the `EQUAL` conditions. `EQUAL` conditions alone are never rejected beyond the support check.
- Student-t: no `INTERVAL` mode, whatever its bounds.
- Every mode is one of the three `ConditionMode` values. Any other integer is rejected.
- `modes`, `lower` and `upper` have shape (d,), or one of the batch shapes above. Another shape raises `ValueError` when the call is traced.
- A rejected condition never returns a scenario: `ValueError` on a direct call, and a checkify error under `jax.jit` or `jax.vmap`.
- Loading a saved scenario runs the same checks, with the same errors (FR-026).

**Accuracy** (FR-023, empirical beta): with the interval probability at 1e-12 or more, conditional quantiles at p from 0.001 to 0.999 are within a relative 1e-8 of the reference, and conditional CDFs within 1e-10. Outside that range of p, the quantile stays valid (finite, inside its interval, non-decreasing in p), kept inside the safe range of FR-019, with best-effort accuracy. From an interval probability of 1e-12 down to 1e-300 results stay valid, and accuracy is best-effort.

**All variables `EQUAL`** is allowed: `rvs` repeats the values, the `cdf` steps and `ppf` return the values, and `logpdf` is 0.

**All variables `FREE`** gives the unconditional model: the same `logpdf` and `pdf`, and each variable's `cdf` and `ppf` equal its marginal's, within the documented tolerances.

**The conditioned support** is the set of points where every non-`EQUAL` variable is inside its marginal's support and inside its interval, if it has one. Inside it, `pdf` is strictly positive and `logpdf` finite. Outside it, `pdf` is 0 and `logpdf` is −∞.

**Streams** (FR-021): each non-`EQUAL` variable draws from its ID's stream, the empirical beta row choice draws from the row stream, and an `EQUAL` variable draws nothing.

**Output shapes** are always length d:
- `rvs` returns `(size, d)`, with `EQUAL` columns repeating the value.
- `cdf` and `ppf` work per dimension, returning `(..., d)`, with `EQUAL` columns degenerate: the CDF is a step at the value, and `ppf` returns the value.

## Lifecycle

```text
data (n,d) or (B,n,d) + marginal entries + variable_ids
        │  fit_copula (certify marginals, ranks/tau, padding, Higham, ν grid)
        ▼
MetalogCopula ──condition(modes, lower, upper)──▶ ConditionalMetalogCopula
   │   ▲                                              │   ▲
 dumps loads                                        dumps loads
   ▼   │                                              ▼   │
 JSON (contracts/json-format.md)                    JSON (parent + modes/lower/upper)
```

Models are immutable. A new condition produces a new conditional object, and refitting produces a new model.
