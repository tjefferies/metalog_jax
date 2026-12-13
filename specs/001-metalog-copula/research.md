# Research: Copulas with Metalog Marginals

**Feature**: [spec.md](spec.md) · **Plan**: [plan.md](plan.md) · **Date**: 2026-12-09, revised 2026-12-10

The Technical Context has no NEEDS CLARIFICATION items. The spec's clarifications (sessions 2026-12-09 and 2026-12-10) and the constitution-check decision on variable IDs settled the open product questions. This document records the algorithmic and engineering decisions behind the plan. The codebase facts were read from `origin/development` at version 3.0.2.

**Revised 2026-12-10**, after the spec's second clarification session:
- **New:** R20 (logit-scale evaluation), R21 (rank-lattice evaluation) and R22 (what "identical" covers).
- **Changed:** R1, R2, R6, R7, R9, R12, R14, R15, R16, R17, R18 and R19.
- **Changed after the consistency analysis (2026-12-10):** R6, R7, R16, R19, R20 and R21. They now state the range of p the conditional quantile tolerance covers, what working memory may grow with, that a batched fit is all or nothing, and that the marginal quantile step's compilation is a recorded exception.
- **Changed after the second consistency analysis (2026-12-10):** R15, R16, R18, R19 and R22. They now state the load-time checks of saved ranks and mode values, the rest of the caller choices that may compile anew, query tiles for every evaluator, the benchmark harness files the copula phase touches, SC-008 as a comparison of measurements, and that padded against unpadded evaluation is held to a tolerance.
- **Changed after the marginal logit-scale tests (2026-12-10):** R20. It now states where the round trip `_cdf_logit(_ppf_logit(t))` = t holds near a finite bound, and why it can't hold closer.
- **Changed after the special-function implementation (2026-12-10):** R3 and R17. R3 now states the range of a that `gammaincinv` meets 1e-12 over, and R17 lists every tuning Enum member with its current value.
- **Changed after the empirical beta reference (2026-12-11):** R6 and R19. They now state that the copula's margins are exactly uniform for data without ties only.
- **Changed after the conditional sampling tests (2026-12-11):** R7 and R20. For an `INTERVAL` variable the clamp on copula-scale logits now widens to take in the interval, capped at ±`_LogitScale.BOUND`, so a tail interval past ±logit(EPS) keeps its samples and quantiles inside it (spec clarification, session 2026-12-11).
- **Changed after the multivariate t CDF implementation (2026-12-12):** R12 and R17. R12 now states how `mvt_cdf` is built, what it costs at the placeholder lattice size and at the size the test grid needs, and that the scipy reference is set by `maxpts` and a seed. R17 lists `_Blocks.LATTICE_POINTS`.
- **Changed after the multivariate t CDF's lattice was sized (2026-12-12):** R12 and R17. No fixed lattice size meets both the accuracy and the time on the reference laptop, so each query's lattice now grows in stages until its own error estimate has stayed within 1e-4. R12 states the rule, how it is built, what was measured and how a query still gives the same result alone as in a batch. R17 lists the new `_MvtCdf` and `_Blocks` members.
- **Changed after the stopping rule moved to two stages in a row (2026-12-12):** R12 and R17. A query now stops once its error estimate has been within 1e-4 at two stages in a row, not three (`_MvtCdf.CONFIRMING_STAGES` = 1). R12 gives the measurements behind the change: the test grid, a harder set of strongly correlated queries under both rules, and the times.
- **Changed after sampling under `jax.vmap` was found to round by batch shape (2026-12-13):** R17 and R22. Fixed tiles keep a point's result the same within one call, but a caller's `jax.vmap` adds its batch axis to the tile, and XLA's code for that shape rounded some samples differently. The samplers now map each member of such a batch alone (`_each_member_alone`). R22 states what that keeps bit-equal, that a batch of B costs B times one member, and that a batch taken inside a derivative is equal within rounding only.
- **Changed to match the batched fit as built (2026-12-13):** R16. On a direct call a batch is `jax.vmap` of the marginal step and then of the copula step, and a failed batch refits its datasets alone, in order, so the first that fails raises its own error. Inside a transform a batch is `lax.map` of the checkified 2-D fit with one `check_error`. The marginals go through the single-variable fits, not `fit_grid`.
- **Changed after the inverse beta was found to round by its place in a tile (2026-12-13):** R17 and R22. A barrier in the inverse beta's start keeps arm64 from fusing a multiply-subtract into an FMA in half of each 4-wide loop body, so a point's result no longer depends on its place in its tile.
- **Why R20 and R21 exist:** the spec now requires conditional accuracy deep in a tail (FR-023), and limits the time of the empirical beta joint CDF and of conditional quantiles (SC-011). The earlier design met neither. The measurements behind that are in "Measured costs" below.

## Codebase facts the design relies on

- **The metalog `pdf` and `logpdf` take a probability y ∈ (0, 1),** not a value x. They return the density at x = ppf(y). `cdf(x)` inverts `ppf` by bisection on the logit scale, and `sf`/`logsf` use the complementary logit, so they're accurate in the upper tail (`metalog_jax/base/core.py`).
- **Sampling helpers exist:** `_hdr_uniforms(prng_params, size)` draws trial `trial + i` for draw i. `_jax_uniforms(key, size)` draws open-interval float64 uniforms. `MetalogRandomVariableParameters` carries `prng_params` (`JaxUniformDistributionParameters(seed)` or `HDRPRNGParameters`), `size` and `max_draws`.
- **Fitting entry points:** `fit(data, MetalogParameters, ...)` and `fit_spt_metalog(...)` in `metalog_jax/metalog.py`. Parameter classes live in `metalog_jax/base/parameters.py`: `MetalogParameters` has static `method`, `num_terms` and `term_order`; `SPTMetalogParameters` has `alpha`.
- **`CustomIntEnum`** is in `metalog_jax/base/enums.py`. `assert_condition` and `hdrprng` are in `metalog_jax/utils.py`.
- **JAX special functions:** `betainc`, `betaln`, `gammainc`, `gammaincc`, `gammaln`, `ndtr`, `ndtri` and `log_ndtr` exist. There's no `betaincinv` or `gammaincinv`. `jax.scipy.stats.t` has only `pdf` and `logpdf`.
- **Logit-scale marginal code exists, privately.** `MetalogBase._cdf_logit(q)` returns logit(cdf(q)), and `_unbounded_ppf_at_logit` with `_from_unbounded` evaluates the quantile function at a logit. `cdf`, `sf`, the moments and `mode` are built on them. No public method takes or returns a logit, and `isf(q)` is `ppf(1 − q)`, so it loses precision in the upper tail.
- **The benchmark harness already times the way SC-011 asks.** `benchmarks/gpu/measure.py` times a first run, which includes compilation, then up to `repetitions` (3 in `benchmarks/cpu/plan.json`) further runs, and reports the fastest.

## Measured costs (Apple M3, 8 cores, 8 GB: the reference laptop; 2026-12-10)

Throwaway timings on jitted float64 kernels, each the fastest of 3 runs after the first. They size the design. They aren't benchmark results, and each PR measures its own.

| Kernel | Time |
|---|---|
| `jax.scipy.special.betainc`, at a + b = 100,001 and at (ν/2, ½) alike | about 1.3 µs per element |
| One beta chain term, exp(a·log u + (b−1)·log(1−u) − constant) | about 5 ns per element |
| Chain over an 8,700-point window of the rank lattice (R21) | about 85 µs per query and variable |
| Density tile: a (256 × 40)·(40 × 100,000) multiply, then logsumexp | 0.04 s, so about 1.5 s for 10,000 points |
| Joint CDF gather and product over 100,000 rows × 20 variables | about 1 ms per query point |

What the 1.3 µs means at n = 100,000 and d = 20, with the earlier design:
- **Empirical beta joint CDF at 1,000 points:** 1,000 × 100,000 × 20 `betainc` calls, about 2,600 s. SC-011 allows 10 s.
- **1,000 conditional quantile rows:** 100 bisection steps, each a sum of `betainc` over every row: about 2 × 10¹¹ calls.
- **The ν grid:** 18 × n × d t quantiles at about 13 `betainc` calls each, about 600 s.

R21 and the change to R9 are the response.

---

## R1. Inverse regularized incomplete beta, `betaincinv(a, b, p)`

- **Decision:** a fixed-iteration solver.
  - **Starting point:** Algorithm AS 109 (Majumder & Bhattacharjee 1973; Cran, Martin & Thomas 1977), the same one Numerical Recipes §6.4 uses.
  - **Refinement:** Halley steps on `betainc`, with the derivative from `exp(log beta pdf)`.
  - **Safeguard:** a bracket [lo, hi] updated every step. A step that leaves the bracket falls back to bisection.
  - **Symmetry:** solve on the smaller of p and 1−p, using I_x(a,b) = 1 − I_{1−x}(b,a), so upper-tail quantiles keep full precision.
  - **Iteration counts:** `_InverseBeta.HALLEY_STEPS` and `_InverseBeta.BISECTION_FALLBACK`, run with `lax.fori_loop` so the code jits and vmaps.
  - **Both sides, in and out (R20):** the solver takes p and its complement 1 − p as two arguments, and returns x and 1 − x, each to full relative precision. It solves for whichever of x and 1 − x is smaller: it compares p with I_½(a, b), and when x > ½ it solves I_y(b, a) = 1 − p for y = 1 − x. Callers turn the pair into logit(x) = log x − log(1 − x).
- **Rationale:** one routine serves the t quantile, truncated-beta sampling for empirical beta, and the HDR path. A fixed iteration count gives fixed shapes and vmaps.
- **Reference:** `scipy.special.betaincinv`. Target relative error ≈ 1e-12 over a ∈ [0.25, 1e5], b ∈ [0.25, 1e5], and p from 1e-300 to 1 − 1e-16, and also where one shape parameter is up to 5e5 and the other at most 50, which covers the t functions' a = ν/2 ∈ [0.25, 5e5] with b = ½ (R2). Quantiles below the smallest normal float64 are out of range.
- **Alternatives considered:** pure bisection, which needs about 1,000 steps for full precision in the tails; and a Newton method without a bracket, which diverges near 0 and 1.

## R2. Student-t CDF and quantile

- **Decision:**
  - **CDF:** for t ≤ 0, F(t) = ½·I_{ν/(ν+t²)}(ν/2, ½), and F(t) = 1 − F(−t) for t > 0. That's evaluated directly on the small side, so it's accurate in both tails.
  - **Quantile:** for p ≤ ½, x = I⁻¹(2p; ν/2, ½) through R1, then t = −√(ν(1−x)/x). The result is mirrored for p > ½.
  - **Logit-scale forms (R20):** the CDF is also returned as a logit, from the small-side probability p_s = F(−|t|): logit F(t) = sign(t)·(log(1 − p_s) − log p_s). The quantile also takes a logit, and reads the smaller of p and 1 − p from it. Neither rounds a probability near 1.
- **Rationale:** the closed forms come straight from the beta relation (Abramowitz & Stegun 26.7.1), and they reuse R1.
- **Reference:** `scipy.stats.t.cdf` and `scipy.stats.t.ppf`, for ν from 0.5 to 1e6.
- **Alternatives considered:** Hill's (1970) direct quantile algorithm. It's faster, but approximate, and would still need refining, so it could serve as a starting point if benchmarks require.

## R3. Inverse regularized lower incomplete gamma, `gammaincinv(a, p)`

- **Decision:** a starting point from DiDonato & Morris (1986), then fixed Halley steps on `gammainc` with a bracket. The iteration counts are in `_InverseGamma`.
- **Rationale:** Genz–Bretz (R12) needs one χ_ν radial variate per lattice point: s = √(2·P⁻¹(ν/2, w)). These depend only on the lattice and ν, not on the query, so they're computed once per call.
- **Early exit in the forward function:** the series and the continued fraction of P(a, x) run in a `lax.while_loop` over each tile of `_Blocks.SPECIAL_FUNCTION` points. A point evaluates only the one its side of x = a + 1 uses, and stops at its own settled term: the series at the first term that leaves its sum unchanged, the continued fraction at the first factor within one ulp of 1. The loop only decides when the whole tile may stop, so a point's result doesn't depend on its neighbours (R22). `_InverseGamma.FORWARD_TERMS` is the cap.
  - **Against running every term:** the series is bit-for-bit the same, because its terms decrease below x = a + 1. The continued fraction isn't: with every term, factors a few ulps from 1 kept being multiplied in after it had converged. Over a grid of a ∈ [0.25, 1e5] and x from 1e-6·a to 1000·a, Q(a, x) moved by at most 7.9e-14 relative and `gammaincinv` by at most 3.5e-14, and the error against 60-digit mpmath fell on average (largest error unchanged at 7.6e-13, at a ≈ 8e4).
  - **Measured (reference laptop, 2026-12-12; throwaway timings):** `gammaincinv` over 1e5 uniform p went from 43 µs a point at any a to 0.75 µs at a = 1, 1.3 µs at a = 2.5 and 1.5 µs at a = 25.
  - **Derivatives:** forward-mode works as before. Reverse-mode no longer does (`lax.while_loop`); nothing in the library takes one through `gammaincinv`.
- **Reference:** `scipy.special.gammaincinv`. Target relative error ≈ 1e-12 for a ∈ [0.25, 1e5] and p from 1e-300 to 1 − 1e-16. Above a = 1e5 it's out of range: the forward function P(a, x) needs about 9·√a terms near x = a, more than `_InverseGamma.FORWARD_TERMS` (3000) gives. Larger a would need more terms or Temme's uniform asymptotic expansion.

## R4. Exact Kendall's tau-b in O(n log n), vectorized (Knight 1966)

- **Decision:**
  - **Sort:** sort the pairs lexicographically by (x, y). Pairs tied in x are then ordered by y, so they never count as inversions.
  - **Discordance:** the number of discordant pairs n_d is the number of strict inversions in the resulting y sequence.
  - **Counting inversions with fixed shapes:** use dense integer y ranks in [0, n_pad), and process the bits from most to least significant, one bit per `log2(n_pad)` level (static). At each bit level, within groups that share the higher bits, a segmented cumulative sum counts the pairs "earlier element has bit 1, later element has bit 0". Each group is then stably partitioned by that bit, with an O(n) cumsum-and-scatter step. That's O(n) per level and O(n log n) in total.
  - **Tie counts:** n₁ (tied in x), n₂ (tied in y) and n₃ (tied in both) come from run lengths of the sorted arrays.
  - **Formula:** τ_b = (n_c − n_d)/√((n₀−n₁)(n₀−n₂)), where n_c = n₀ − n₁ − n₂ + n₃ − n_d.
  - **Padding:** padded rows sort last, with maximal equal values, so they add no inversions. The masks drop them from the tie counts.
  - **All pairs of columns:** the d(d−1)/2 pairs are vmapped.
- **Rationale:** it's exact and deterministic (FR-007, FR-009), and it meets SC-011 at n = 100,000 and d = 20: 190 pairs × about 1.7M operations each.
- **Reference:** `scipy.stats.kendalltau(variant="b")`, including heavily tied data.
- **Alternatives considered:**
  - Blocked O(n²): about 10¹² comparisons at the design scale. Rejected (spec clarification).
  - Subsampling: not deterministic and not exact. Rejected (spec clarification).
  - A Fenwick tree: sequential and slow under `fori_loop`.

## R5. Ranks, padding, and a traced row count

- **Decision:**
  - **Ranks:** average ranks per column, computed from a sort plus run-length averaging over tied runs. The ranks are floats, and can be halves.
  - **Padding:** rows are padded to n_pad, the next power of two at or above max(n, `_RankPadding.MIN_ROWS` = 64), with a boolean mask.
  - **Static vs traced:** **n_pad is static, and the true row count n is a traced leaf.** The beta parameters are a = R and b = n + 1 − R, with n traced.
- **Rationale:** if n were static, every new n would recompile. With n traced, only n_pad selects a compiled shape (FR-012, SC-007). The padded rows' log weight is −∞, so the mixture is exact.
- **Correction:** SPEC_COPULA.md listed "true row count" among the static fields. That's superseded here.

## R6. Empirical beta evaluation as a matrix multiply

- **Decision:**
  - **Inputs are logits (R20).** Every kernel takes T = logit(U). From it, L = log U = log_sigmoid(T) and L̄ = log(1 − U) = log_sigmoid(−T), both exact in both tails.
  - **The matrix multiply:** for query points with logits T (M×d), the log of row i's product of beta densities is s_i = [L | L̄]·[R_i − 1 | n − R_i]ᵀ − c_i, where c_i = Σ_j betaln(R_ij, n+1−R_ij) is precomputed once per model.
  - **The copula density:** log c(U) = logsumexp_i(s_i + log w_i), with w_i = mask_i / n.
  - **Tiling:** evaluation is tiled over queries (`_Blocks.QUERY`) and rows (`_Blocks.ROW`). An online logsumexp across row tiles keeps memory at O(QUERY × ROW). Test: the compiled density evaluation's temporary memory (`jax.jit(...).lower(...).compile().memory_analysis().temp_size_in_bytes`, where the backend reports it) is the same at (n_pad, M) = (2¹², 2¹⁰) and (2¹⁶, 2¹⁴). The CDF kernels are tested differently, because their window grows with √n_pad (R21).
  - **Joint density:** log f(x) = log c(t) + Σ_j log m_j(t_j), where t_j = logit F_j(x_j) and m_j is the marginal's density, both evaluated on the logit scale (R20).
  - **Joint CDF and copula CDF:** the mean over rows of Π_j I_{u_j}(R_ij, n+1−R_ij). The factors come from the rank-lattice evaluation (R21), not from `betainc` per row: one chain per query point and variable, then a gather and a product per row, tiled over queries (`_Blocks.CDF_QUERY`) and rows.
  - **Sampling:** the row is i = min(⌊u_row·n⌋, n − 1), with u_row from the row stream (R14). Real rows come first in the padded arrays, so no search is needed. Variable j's value is the marginal quantile at logit(v_j), where v_j = I⁻¹(u_j; R_ij, n+1−R_ij) from R1 and u_j comes from variable j's stream. Nothing in variable j's sample depends on another column, which is what makes the samples invariant to variable order (R14).
  - **Uniform margins need data without ties.** Without ties each column's ranks are 1 to n, and (1/n)·Σ_{r=1..n} I_u(r, n+1−r) = u, so every margin of the copula is uniform. With ties the average ranks can be halves, the identity no longer holds, and the margins are close to uniform but not exactly: the NumPy reference measured errors of 0.05 to 0.07 on heavily tied data with n = 30. The density still integrates to 1, because each row's product of beta densities does, and the CDF is still a valid CDF. Segers, Sibuya & Tsukahara (2017) assume no ties. The model with ties is the average-rank empirical beta copula.
- **Rationale:** at the design scale, 10,000 densities take about 1.5 s on the reference laptop (measured, above). The joint CDF at 1,000 points is 20,000 chains (about 1.7 s) plus 1,000 gather-products (about 1 s). 10,000 samples are 200,000 beta inversions, about 3.5 s at 13 `betainc` calls each. Tiling meets FR-015.
- **Reference:** a NumPy implementation of Segers, Sibuya & Tsukahara (2017), eqs. (2.2)–(2.4), in `tests/unit/copula/reference.py`.

## R7. Empirical beta conditionals

- **Decision:**
  - **Encoding:** a condition is a traced `modes` array (`FREE`=0, `EQUAL`=1, `INTERVAL`=2) plus `lower` and `upper` arrays. `EQUAL` reads `lower`. `INTERVAL` is (lower, upper], with ±∞ allowed.
  - **Partial overlap:** interval bounds are clipped to each marginal's support implicitly, because the marginal CDF is 0 (logit −∞) at or below the lower bound and 1 (logit +∞) at or above the upper bound. A partly overlapping interval therefore gives the same u-interval as its clipped version. The scenario keeps `lower` and `upper` as given. Intervals with lower ≥ upper, and intervals entirely outside the support (u_hi ≤ u_lo after mapping), fail through `assert_condition`.
  - **`EQUAL` values and the open support (FR-025):** an `EQUAL` value must lie strictly inside the marginal's support. The check is on the value scale, against the marginal's bounds (lower_bound < x < upper_bound, with whichever bounds exist), not on u, because the marginal CDF can't tell a bound from a point outside. A value on a bound fails with the same error as a value outside. A bound is still valid as the end of an `INTERVAL`.
  - **`EQUAL` values in a far tail are never rejected.** Inside the support the marginal's logit is finite (within ±`_LogitScale.BOUND`), so log u and log(1 − u) are finite, every row's log weight is finite, and the weights renormalize in log space.
  - **No conditions, and the whole-line interval (FR-021):** with every mode `FREE`, the weights are mask/n and every formula below reduces to the unconditional one. An `INTERVAL` from −∞ to +∞ has mass 1 in every row, so it gives the same results as `FREE`, and is stored as given.
  - **Log row weights:**
    - for each `EQUAL` dimension, the R6 GEMM restricted to `EQUAL` columns;
    - plus, for each `INTERVAL` dimension, Σ_j log(I_{hi}(a,b) − I_{lo}(a,b)).
  - **Interval masses** are computed on whichever side keeps precision: lower-tail I, or the upper tail 1 − I. The rank-lattice evaluation (R21) returns both for every row from positive sums, and the bounds arrive as logits (R20), so a mass of 1e-12 in either tail keeps its relative accuracy. The difference uses `log(exp(A) − exp(B))` in log space.
  - **Accuracy deep in a tail (FR-023):** quantiles at p from 0.001 to 0.999 within a relative 1e-8, and CDFs within 1e-10, are required while the interval probability P is at least 1e-12. The range of p is sized to the safe range of R20: at P = 1e-12 and p = 0.999, an upper-tail quantile sits at 1 − u ≈ 1e-15, above the clamp at 2⁻⁵³ ≈ 1.1e-16. For p outside the range the solve still runs, its logit is clamped to the safe range of R20 (±logit(`_UniformClamp.EPS`), widened to take in the interval) before the marginal quantile, and the result is valid (finite, inside the interval, non-decreasing in p) with best-effort accuracy. That needs three things, and the earlier u-scale design had none of them for the upper tail: interval bounds as logits, not as a u that has rounded toward 1 (R20); masses from positive sums on the small side (R21); and the conditional quantile solved and returned on the logit scale, then mapped through the marginal's logit-scale quantile (R20). Between 1e-12 and the 1e-300 limit the same code runs, and the results stay valid: samples inside their intervals, finite densities, CDFs in [0, 1] and non-decreasing. Accuracy there is best-effort, and the docstrings say so.
  - **The near-impossible-condition rule (FR-025), for empirical beta only:**
    - **What's measured:** the probability of all `INTERVAL` conditions together, given the `EQUAL` conditions: log P = logsumexp_i(log w_i^EQ + Σ_{INTERVAL j} log mass_ij) − logsumexp_i(log w_i^EQ). Here log w_i^EQ holds the `EQUAL` beta-density terms (all 0 when there's no `EQUAL` dimension) plus log(mask_i/n).
    - **The threshold:** if log P < `_Floors.LOG_INTERVAL_PROBABILITY` (log 1e-300 ≈ −690.8), the call fails through `assert_condition`.
    - **What's never rejected:** `EQUAL` conditions alone, however far in a tail. Their weights are renormalized in log space, so nothing degenerates. With no `INTERVAL` dimension, P = 1 and the rule can't trigger.
    - **Student-t:** never applies, since its conditions are equality-only.
  - **`rvs`:** a categorical row draw from the weights (inverse CDF on the row stream's uniform, over the cumulative weights). Then one uniform per non-`EQUAL` variable, from that variable's stream (R14). An `EQUAL` variable draws nothing. `FREE` dimensions use I⁻¹ on u. `INTERVAL` dimensions use I⁻¹(I_lo + u·(I_hi − I_lo)), which is an exact truncated beta, taken on the small side as R1 allows.
  - **`cdf` per dimension:** G_k(u) = Σ_i w_i^(k)·I_u(a_ik, b_ik), renormalized on the interval for an `INTERVAL` dimension. For that dimension w^(k) leaves out the dimension's own interval mass. Rows with equal ranks share one beta distribution, so G_k is a sum over the rank lattice: the weight below the window (a stored cumulative sum) plus the windowed chain (R21). One evaluation costs one chain, not n `betainc` calls.
  - **`ppf` per dimension:** a bracketed Newton solve of G_k(u) = p on logit(u), inside [logit u_lo, logit u_hi]. The derivative is the mixture density, which the same chain gives for free. The step count is `_ConditionalPpf.NEWTON_STEPS`. The result's logit is kept inside ±logit(`_UniformClamp.EPS`), widened to take in the interval for an `INTERVAL` dimension (R20), then mapped through the marginal's logit-scale quantile. As built:
    - **Start:** a bisection over the lattice for the point where the cumulative share of the conditional mass reaches p, then that lattice point's truncated beta quantile (`betaincinv`) at the remaining share. This is mitigation 1's start; a start from the mean of the weights stalled on spiky or bimodal weights.
    - **Residual:** on the small side, log G_k − log p while G_k ≤ ½ and log(1 − G_k) − log(1 − p) above, so a tail quantile keeps its relative accuracy. The Halley step on that log residual is taken while its correction is at most ½, a Newton step otherwise.
    - **Safeguards:** each step takes the first candidate inside the bracket from: the log-scale Halley or Newton step, a Newton step on G_k itself (for plateaus between lattice clusters), Illinois false position (Dowell & Jarratt 1971), and bisection. Every iterate narrows the bracket.
    - **Validity below underflow:** where G_k and 1 − G_k both underflow to 0 (a joint tail far past 1e-12), the CDF falls back to the uniform law on the interval, so results stay in [0, 1], non-decreasing and inside the interval.
  - **`logpdf` over the non-`EQUAL` dimensions:** logsumexp_i(log w_i^EQ + Σ_{non-EQ} log f_ij(u_j)) − log Z + Σ_{non-EQ} log m_j(u_j), where log Z = logsumexp_i(log w_i^EQ + Σ_{INTERVAL} log mass_ij). It's −∞ outside the conditioned intervals.
  - **Every variable `EQUAL`:** allowed. `rvs` repeats the values, each `cdf` is a step at its value, each `ppf` returns the value, and `logpdf` is 0 (the empty sum over free variables). These come from the general formulas with masks, not a special case.
  - **Batches of conditions (FR-022):** `condition` on one model takes `modes`, `lower` and `upper` of shape (d,) or (K, d). On a batched model of B fits it takes (d,), shared by every fit, or (B, d), one per fit. It's a `jax.vmap` of the single-condition path, and the result's leaves carry the leading axis. Each slice matches conditioning alone, within the tolerances of FR-011 for a batched model.
- **Rationale:** all of this is exact (FR-023): closed forms, with no sampling or approximation error beyond floating point and the solver's stated residual. The traced modes give one compile per d (FR-022).
- **Reference:** the NumPy reference, plus `scipy.optimize.brentq` on its conditional CDF. For tail intervals the reference works on the small side too, from the marginal's logit t: the upper tail is 1 − I_u(a, b) = I_{1−u}(b, a), `scipy.special.betainc(b, a, sigmoid(−t))`, exact because 1 − u = sigmoid(−t) is. `scipy.special.betaincc(a, b, u)` is the same tail in exact arithmetic, but it takes a u that has rounded toward 1, and loses the relative accuracy of a small upper tail. So the reference is accurate enough to check a relative 1e-8.
- **Risk:** SC-011's 1,000 conditional quantiles. Read as a `ppf` call on a (1,000, 20) array, that's 20,000 solves at about 85 µs a chain: about 13 s with 8 Newton steps, over the limit. PR 3 measures it. Mitigations, in order:
  1. Halley steps (the chain also gives the second derivative), from a starting point taken from the marginal weights, to reach 4 or 5 steps;
  2. a narrower window where only absolute accuracy matters (no tail interval on that variable);
  3. evaluate only the integer half of the lattice when a column has no ties, chosen by `lax.cond` on a stored flag.

  If the limit still can't be met, the criterion goes back to the spec. The measurement isn't made easier.

  **Measured (PR 3, 2026-12-11, reference laptop):** SC-011 as stated (n = 100,000, d = 20, one `EQUAL`, one `INTERVAL` above the 90th percentile, the rest `FREE`, a (1,000, 20) `ppf`, jitted second call) takes 5.6 s, with max |G_k(ppf(p)) − p| = 1.6e-12. Mitigation 1 is in (the Halley step and the lattice start). Mitigations 2 and 3 weren't needed. The rest of the gain is in R21: the window sums by parts, so one chain gives the CDF pair, the slope and the curvature without a second pass.

## R8. Student-t correlation: tau → ρ, positive definiteness, Higham

- **Decision:**
  - **ρ:** ρ_jk = sin(π·τ_b,jk/2), from R4 (Lindskog, McNeil & Schmock 2003).
  - **Positive-definiteness check:** symmetric, unit diagonal, and the smallest `eigh` eigenvalue ≥ `_Floors.EIGENVALUE` (1e-10), confirmed by a successful Cholesky. The same check runs at load, so the floor can only go down (R15).
  - **Repair:** if the check fails, Higham's (2002) alternating projections with Dykstra's correction (`_Higham.ITERATIONS`). Then eigenvalues are clipped to the floor and the matrix is rescaled to a unit diagonal, and `projected` is set to True.
  - **Under vmap:** projection runs under `lax.cond`, so batched fits stay traceable.
  - **The check ends where the repair does (decided in PR 4):** clip-and-rescale leaves the smallest eigenvalue within rounding of the floor, on either side: the rescaling lowers it by a relative amount no larger than the projection's remaining negative eigenvalue, and `eigh` adds its own error. The d = 4 indefinite case gives 9.99998e-11 and a singular one 1.0000012e-10. A check of "smallest eigenvalue ≥ 1e-10" would reject a matrix the library had just repaired, and a file it had just saved. So the floor check allows a stated slack, d·eps·|λ|_max (eps the float64 machine epsilon), the order of a symmetric eigensolver's backward error (Golub & Van Loan 2013, §8.1): the smallest eigenvalue must be ≥ `_Floors.EIGENVALUE` − d·eps·|λ|_max. The repair stays the reference's single clip and rescale, so a repaired matrix matches `floor_eigenvalues(higham_nearest_correlation(ρ, iterations=100), 1e-10)` to rounding. Iterating clip-and-rescale or clipping above the floor would also work but changes the repaired matrix and adds a tuning constant, and the slack is still needed for `eigh` at load. The slack only loosens the check by rounding, so FR-028 (the floor can only go down) holds. The whole check (exact symmetry, exact unit diagonal, floor less slack, finite Cholesky factor; NaN fails) is one private function, `student_t._is_valid_correlation`, that fit and load both call. Measured on 300 random indefinite and singular matrices, d = 2 to 8: every repaired matrix passed, the worst shortfall was 1.1e-15 and the largest difference from the reference 3e-15.
  - **The reference's arguments:** the library runs exactly `_Higham.ITERATIONS` steps with no convergence test. The reference's `tolerance=0.0` stops early only when an iterate repeats exactly, so `iterations=_Higham.ITERATIONS.value` runs the same steps.
- **Reference:** the closed-form τ = (2/π)·arcsin ρ, recovered on samples from `scipy.stats.multivariate_t`, and a NumPy Higham reference on known non-PD inputs.

## R9. Choosing ν by profile likelihood

- **Decision:**
  - **Pseudo-observations:** u_ij = R_ij/(n+1). The R6 padding mask excludes padded rows.
  - **One quantile per rank, not per cell:** the pseudo-observations lie on the rank lattice, u = h/(2(n+1)) for h = 2, …, 2n. For each ν the t quantile is computed once per lattice point and gathered to the n × d cells. The lattice is symmetric about ½ and t⁻¹(1 − u) = −t⁻¹(u), so half of it is computed: n quantiles for each ν, not n × d.
  - **The profile likelihood:** for each ν on the grid `_DfGrid.VALUES` = (2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100), ℓ(ν) = Σ_i [log t_{ν,P}(q_i) − Σ_j log t_ν(q_ij)], where q = t_ν⁻¹(u).
  - **The grid is mapped,** one ν at a time with `lax.map` (vmapped until PR 4's measurement, below), and ν̂ = argmax. `df_method` records `PROFILE_LIKELIHOOD`. With a user `df`, the grid is skipped and `df_method` is `FIXED`.
- **Rationale:** a fixed grid means one compile, no optimizer tuning, and determinism.
- **Risk:** the t quantiles are the costliest part of the t fit. Per cell they would take about 600 s at the design scale (measured costs, above). Per lattice point they take 18 × 100,000 solves, about 30 s at 13 `betainc` calls each, still over SC-011's 10 s. PR 4 measures it. Mitigations, in order:
  1. a t quantile starting point from Hill (1970), accurate enough to cut the Halley steps to 3 or 4 (about 9 s);
  2. golden-section search on log ν over the same range, which takes about 10 evaluations, not 18;
  3. a t CDF that doesn't go through `betainc`: for the fixed second parameter ½, a dedicated series or continued fraction.
- **PR 4's measurement (T071), on the reference laptop:** the fit at n = 100,000 and d = 20 took about 33 s, of which the 18 × 131,072 lattice quantiles took about 29 s; the rest of the fit, with ν fixed, about 3 s. The other five Student-t lines were within 10 s.
  - **Mitigation 1, applied:** `_special._t_inverse_beta` starts the quantile's solve from Hill's (1970) Algorithm 396, as R's `qt` states it (exact at ν = 2; AS 109's start at ν ≤ 1, where Hill's isn't defined), and takes `_InverseT.HALLEY_STEPS` = 2 bracketed Halley steps, not `_InverseBeta.HALLEY_STEPS` = 8. Over the grid and the lattice at n = 100,000 the first step was at most 6e-5 in log x and the second at most 2e-14, so no tile needed the bisection fallback, which still guards every other input. The start is formed as log(t²/df), never as |t| squared, and with no division of a point's value by a function of ν alone: either one rounds differently under `vmap` with ν unbatched, and two Halley steps don't wash a start's last bit out of the root, so a vmapped sample wouldn't be the unbatched one bit for bit (R22). The side test (one `betainc` at x = ½) stays, so each quantile costs 3 `betainc` evaluations, not about 9. The lattice quantiles dropped to about 10 s and the fit to about 13.5 s: still over.
  - **Mitigation 3 before 2, by the user's decision:** mitigation 2 changes `fit_copula`'s documented result (ν̂ on the grid) and the whole profile `_profile_df` returns, so the user chose to apply mitigation 3 first, which keeps every contract: ν̂ stays on `_DfGrid.VALUES`, the full profile is still returned, and `fit_copula`'s docs and tests are unchanged.
  - **Mitigation 3, applied:** the Student-t CDF and the quantile's residual use `_special._t_beta_tail`, the incomplete beta function specialized to the t's shapes (df/2, ½) and (½, df/2), not the general `_beta_tail`. The method is the same, the continued fraction or BGRAT, so the accuracy is the same, and `test_special`'s tolerances hold unchanged. Three things make it cheaper. Each point stops taking continued-fraction terms once both of a step's factors settle to 1 (`_settling_continued_fraction`); the loop runs until every point of the tile has stopped, at most `_InverseBeta.CONTINUED_FRACTION_TERMS` steps, so a point's value depends only on its own terms. BGRAT's points take no continued-fraction terms. BGRAT uses the coefficients of b = ½, computed once at import, not the O(N²) recurrence per point, and runs only in a tile with a point that needs it. On the reference laptop a general `betainc` evaluation cost about 1.4 µs: about 0.9 µs for its 300 continued-fraction terms and 0.5 µs for BGRAT. The lattice quantiles dropped from about 10 s to about 1.9 s, and the fit to about 5.3 s, within SC-011.
  - **Bit-identical batches (R22):** under `vmap` with ν unbatched, XLA can rewrite a division of a point's value by a function of ν alone into a product with its reciprocal, which rounds differently. `t_cdf` already did that before PR 4, in `_t_beta_pair`'s t²/ν. Every such division in the t path is now a product with the reciprocal. `test_special` checks `t_cdf`, `t_cdf_logit`, `t_ppf` and `t_ppf_logit` under `vmap(in_axes=(None, 0))` against the unbatched call, bit for bit.
  - **Memory:** with the faster quantiles, the vmapped grid's densities (18 × 131,072 × 20 cells) set the fit's peak memory footprint, about 4.2 GB. `_df_profile` now maps the grid with `lax.map`, one ν at a time, which brought the footprint to about 3.1 GB at the same time.
  - **Mitigation 2, not applied:** it isn't needed. Golden-section search on log ν returns a ν off the grid and only part of the profile.
- **Reference:** recovering a known ν from `scipy.stats.multivariate_t` samples (n = 5,000) within sampling error.

## R10. Student-t sampling (both PRNGs)

- **Decision:**
  - **Sequential exact construction:** with the Cholesky factor L of P and per-variable uniforms u_k:
    - z_1 = t_ν⁻¹(u_1);
    - z_k = √((ν + Σ_{i<k} z_i²)/(ν + k − 1))·t⁻¹_{ν+k−1}(u_k);
    - X = L·z, then the copula uniform is v_j = t_ν(X_j), and the sample is x_j = ppf_j(v_j).
  - **Uniforms:** each variable's stream comes from its ID (R14).
  - **Variable order matters here (FR-018).** z_k depends on the variables before it, and on k through the degrees of freedom ν + k − 1. Reordering the variables keeps each variable's uniform stream and changes the samples. The spec allows that for this family, and the `rvs` docstring says so. The copula uniform goes to the marginal as a logit (R2, R20).
- **Rationale:** exactly d uniforms per draw, with no inverse gamma needed, so jax.random and HDR share one path (FR-017).
- **Reference:** KS of the samples' margins, and their rank correlation against `scipy.stats.multivariate_t` samples. Plus the copula's τ against (2/π)·arcsin ρ.

## R11. Student-t equality conditionals with traced masks

- **Decision:**
  - **Masks:** m is the `EQUAL` mask, and q_S = t_ν⁻¹(F_S(x_S)).
  - **Masked matrices:** P_SS′ = (m mᵀ)⊙P + diag(1−m) and P_FS′ = ((1−m) mᵀ)⊙P.
  - **The conditional:** location μ = P_FS′·P_SS′⁻¹·q (Cholesky solve), scale Σ = (ν + qᵀP_SS′⁻¹q)/(ν+|S|)·(P_FF′ − P_FS′·P_SS′⁻¹·P_SF′) on the free dimensions, and df = ν + |S|, where |S| = Σm is traced.
  - **What it supports:** the closed-form univariate `cdf` and `ppf` per free dimension; a log-space density with marginal t_ν denominators and metalog densities; and sampling through R10 on the conditional, with uniforms from the free variables' IDs.
  - **Intervals:** any `INTERVAL` mode fails through `assert_condition` (FR-023).
- **Rationale:** fixed d×d shapes for any conditioning pattern. That's one compile, and it vmaps.
- **Reference:** `scipy.stats.multivariate_t` conditional formulas (Kotz & Nadarajah 2004, §1.11), on index-sliced matrices in NumPy.

## R12. Multivariate t CDF (Genz & Bretz 2002, 2009)

- **Decision:**
  - **Radial decomposition:** P(X ≤ b) = E_s[Φ_P(s·b/√ν)], where s ~ χ_ν is generated as s = √(2·P⁻¹(ν/2, w₀)) (R3).
  - **The MVN part:** the inner multivariate normal probability uses Genz's (1992) separation of variables with the Cholesky factor, plus Genz–Bretz variable reordering by expected interval width (a traced permutation per query). It needs `ndtr` and `ndtri` only.
  - **The lattice:** a rank-1 Richtmyer lattice (generators √pᵢ, the square roots of the first d primes, so any d has one) with antithetic pairs, randomized by `_MvtCdf.SHIFTS` shifts from the fixed key `_MvtCdf.SHIFT_SEED`. That makes it deterministic (FR-024). Each coordinate is folded by the tent map |2x − 1| before use, as in Genz's own code, which makes the integrand periodic; the antithetic partner of x is 1 − x. Point k is frac(k·√pᵢ + shift), so a longer lattice keeps every point of a shorter one.
  - **The lattice's size is chosen per query (decided 2026-12-12):** a query's lattice grows in stages that end at 1, 1.5, 2, 3, 4, 6, ... times `_MvtCdf.FIRST_STAGE_POINTS` (1,024) points per shift. The query stops at the first stage where its own error estimate is at most `_MvtCdf.ERROR_TARGET` (1e-4) and was at the `_MvtCdf.CONFIRMING_STAGES` (1) stage before it too: two stages in a row, so no query uses fewer than 1,536 points. A query that never meets the rule stops at `_MvtCdf.MAX_POINTS` (131,072) and returns its estimates there, with an error estimate that may be above 1e-4. Every query uses the same sequence of points and the same rule, so the result is a function of the query alone.
  - **As built (`mvt_cdf(df, correlation, upper)` in `_special.py`):**
    - It takes the correlation matrix, not its Cholesky factor, because each query gets its own order: a Cholesky factorization that picks, at each step, the variable least likely to be under its limit given the ones before it at their truncated means. Conditional variances are floored at the float64 spacing, so a singular matrix gives its limit (the comonotone test).
    - The first lattice coordinate gives the radial factor s/√ν, which depends on ν and the lattice only, so the queries of one call share it. The first two stages' factors are computed at the start of a call. A later stage's are computed the first time a query of the call reaches that stage, and kept for the rest of the call: up to 16 × MAX_POINTS × SHIFTS bytes (21 MB), the only memory that grows with the lattice. The other d − 1 coordinates are generated block by block.
    - Queries run in tiles of `_Blocks.LATTICE_QUERIES` (8). The first two stages, which every query runs, are evaluated for a whole tile at once (`jax.vmap`), in blocks of `_Blocks.LATTICE_OPENING_POINTS` (512) points. The later stages run one query at a time, each behind a `lax.cond` that skips a query that has stopped, in blocks of at most `_Blocks.LATTICE_POINTS` (2,048) points. A block is evaluated under every shift at once, so it holds 2 × SHIFTS × its length evaluations, and a query's working memory is a few arrays of that many × d float64 values.
    - The block sizes are what set the speed on a CPU: XLA spreads an elementwise step over several threads only from about 32,768 elements up, and a block below that costs about twice as much per evaluation. A later stage's block holds 40,960 evaluations, 20,480 in the two stages of 1,024 points, or 10,240 in the stage of 512 points that ends at 2,048. A block of the first two stages holds 10,240 per query, which is why a tile runs them together: 81,920. Measured on 1,000 queries at d = 20 (below) under the three-stage rule first chosen: 13.1 s with tiles of 4, 11.0 s with tiles of 8 and 18.8 s with tiles of 16. Under two stages, timed while another job ran on the laptop: 13.0 to 14.3 s with tiles of 4, 13.5 to 13.9 s with tiles of 8 and 18.5 to 19.0 s with tiles of 16, so 8 stays; 4 against 8 is within that session's noise.
    - Each tile's results are written into the results in place, and when the tile size doesn't divide the queries the last tile ends at the last query, overlapping the one before (R22). So no working memory grows with the number of queries (FR-015): compiled at d = 2, `mvt_cdf` needs the same 44.1 MB of temporary memory at 64 queries as at 1,024, most of it the later stages' radial factors, held twice. A unit test asserts the two are equal.
    - The integrand evaluates Φ(x) as ½·erfc(−x/√2), one `erfc` call (`_normal_cdf`), not `ndtr`, which evaluates both `erf` and `erfc` and selects one. Measured on the reference laptop with a fixed lattice (1,000 queries at d = 20, ρ = 0.5, ν = 4, 2,048 points × 10 shifts): 10.8 s becomes 8.0 s, about 265 ns per evaluation becomes about 195, and p moves by at most 1.2e-16 and the error estimate by at most 2e-17. The reordering step keeps `ndtr` and `log_ndtr`: it evaluates them d² times per query, against 2 × SHIFTS × d per lattice point in the integrand. `ndtri` stays: an `erf_inv` form measured slower.
    - Limits of ±∞ are allowed. Uniforms are clamped to [`_UniformClamp.EPS`, 1 − `_UniformClamp.EPS`], so no normal variate is infinite.
    - The Enum values are read when a shape is first compiled; a test that patches them clears JAX's caches first.
  - **A fixed lattice size was measured first, and doesn't work (reference laptop, 2026-12-12; throwaway timings, not benchmark results).** The test grid is 52 cases of three queries each: d ∈ {2, 3, 5, 10, 20}, |ρ| ∈ {0.5, 0.95}, ν ∈ {2, 4, 10, 50}. A case passes when its error estimates and its errors against scipy are all ≤ 1e-4.
    - With 10 shifts, 35 of the 52 cases miss at 2,048 points, 11 at 8,192 and 5 at 32,768, all five on the error estimate alone, at d = 10 and 20. At 65,536 points none does: the largest error estimate is 7.7e-5 and the largest error against scipy 3.4e-5, both at d = 20.
    - At 65,536 × 10, 1,000 queries at d = 20 take about 420 s (with `ndtr` in the integrand and before `gammaincinv` was sped up, R3): 42 times SC-011's 10 s.
    - Most queries don't need that size: 17 of the 52 cases already pass at 2,048 points.
  - **Measured with stages, as built (reference laptop, 2026-12-12; throwaway timings; the timed queries are 1,000 draws from the multivariate t distribution itself, seed 0, ν = 4, every correlation ρ; the time is the fastest of 3 runs after a first run that compiles):**
    - The grid: 52 of 52 cases pass. The largest error estimate is 9.3e-5 and the largest error against scipy 6.9e-5. The results are the same, bit for bit, with MAX_POINTS at 65,536, so no grid query needs more than that.
    - d = 20, ρ = 0.5: 8.1 s (11.1 s for the first run), a largest error estimate of 9.9e-5, no query at MAX_POINTS. A call with one query takes 0.07 s. Peak resident memory of the process: 828 MB, most of it JAX and the compiled code.
    - The other sets were timed for the two-stage rule while another job ran on the laptop, which slowed the runs by up to 1.7 times, so each is given against the three-stage rule timed next to it, and against that rule's time on the quiet laptop. No query is at MAX_POINTS in any.

      | Queries | Two stages, busy laptop | Three stages, busy laptop | Three stages, quiet laptop |
      |---|---|---|---|
      | d = 20, ρ = 0.5 | 13.5 s | 18.6 s | 11.0 s |
      | d = 20, ρ = 0.95 | 27.9 s | 48.8 s | 36.3 s |
      | d = 10, ρ = 0.5 | 3.9 s | 5.4 s | 3.2 s |
      | d = 5, ρ = 0.5 | 1.5 s | 1.5 s | 1.4 s |
      | d = 2, ρ = 0.5 | 0.37 s | 0.53 s | 0.4 s |

      The largest error estimates under two stages are 9.9e-5 at d = 20 and ρ = 0.5, 1.0e-4 at ρ = 0.95, 9.6e-5 at d = 10, 8.7e-5 at d = 5 and 8.0e-5 at d = 2.
  - **Why two stages in a row (decided 2026-12-12, replacing three):** the error estimate comes from 10 shifts, so it is noisy, and a rule that stops at the first estimate within the target picks out the stages where the estimate happens to be low. Measured on the grid and on the 1,000 queries at d = 20, ρ = 0.5:

    | Stages in a row | Grid cases passing | Largest estimate | Largest error against scipy | 1,000 queries |
    |---|---|---|---|---|
    | 1 | 46 of 52 | 9.9e-5 | 1.3e-4 | 5.3 s |
    | 2 (chosen) | 52 of 52 | 9.3e-5 | 6.9e-5 | 8.1 s |
    | 3 | 52 of 52 | 9.1e-5 | 5.8e-5 | 11.0 s |

    Two stages pass the grid and are inside SC-011's 10 s at d = 20 and ρ = 0.5. Three were chosen first, for the wider margin against the reference, and missed the 10 s. A harder set, outside the grid, was then measured for both: correlations ρ^|i − j| with ρ = ±0.95, d ∈ {5, 20}, ν ∈ {3, 30}, and for each of the 8 cases 16 draws from the distribution and 16 points with every limit at a uniform quantile from 0.5 to 0.99, against scipy at `maxpts` of 2,000,000 (d = 5) and 4,000,000 (d = 20), the mean of two seeds, which agree within 4.7e-6:

    | Stages in a row | Largest error against scipy | Largest estimate | Errors above 1e-4 | Errors above their own estimate | Queries at MAX_POINTS |
    |---|---|---|---|---|---|
    | 2 (chosen) | 7.9e-5 | 1.2e-4 | 0 of 256 | 5 | 1 |
    | 3 | 8.6e-5 | 1.2e-4 | 0 of 256 | 8 | 1 |

    The two rules are equally accurate on it. The one query at MAX_POINTS is the same under both (d = 5, ρ = −0.95, ν = 3): its estimate is 1.2e-4 and its error 4e-5 or less. On the grid, 5 of the 156 errors are above their own estimate under either rule, the largest 6.9e-5 against an estimate of 3.8e-5 under two stages, so the estimate is a statistical bound, as stated below, and the model's unit tests hold the error to twice the estimate plus the reference's own error.
  - **Result:** p is the mean over shifts. The error is `_MvtCdf.ERROR_MULTIPLIER` (3) × the standard error across shifts, returned by `cdf_with_error` (FR-024a). It is a statistical bound, and for a query that stopped at MAX_POINTS it may be above 1e-4.
  - **Above d = 20 (FR-024):** the same rule runs, with generators for as many dimensions as asked. The result is returned and deterministic, and its accuracy is best-effort: more queries stop at MAX_POINTS, and their error estimates say so. The `cdf` docstring says so, and points to `cdf_with_error`. A test at d = 25 checks that the result is finite, in [0, 1] and repeatable, and that the error estimate comes back. It doesn't check 1e-4.
  - **A point alone equals the same point in a batch (FR-024), for p and for the error estimate.** The stopping decision compares a float with the target, so a difference of one float64 spacing in an error estimate could change the stage a query stops at. Three things were found to matter, and the code avoids each:
    - *The estimates.* Computed under `jax.vmap` over a batch, a query's mean and standard error across shifts moved by one spacing with the batch size (measured in a prototype). They are computed one query at a time under `lax.map` (`_advance`), by the same compiled code for every query.
    - *The sums.* The first two stages are vmapped over a tile of fixed size, 8, whatever the number of queries; the later stages run one query at a time. So each sum is reduced over the same shape alone as in a batch (R22).
    - *Padding and other queries.* A call with fewer than 8 queries is padded to a tile by repeating the last, and the padding is marked as stopped after the first two stages. The other queries of a tile or a call only decide whether a later stage's radial factors have been computed yet, never their values.
    - A unit test compares 19 queries, seven stopping at 1,536 points and the rest later, in one call against each alone, bit for bit. The timed sets above passed the same check on six queries each. `mvt_cdf` does its own tiling, so a caller may pass all of its queries in one call (which shares the radial factors across them) or tile by tile: the results are the same.
  - **Copula CDF:** the copula-scale CDF uses b_j = t_ν⁻¹(u_j). The joint CDF uses u_j = F_j(x_j) first.
  - **The model's four CDF methods** (`cdf`, `copula_cdf` and their `_with_error` forms) make one call for all their points, to `mvt_cdf_mapped`: `mvt_cdf` with the conversion of a tile's points to its limits (the marginal CDF logits, then `t_ppf_logit`) done inside that tile of `_Blocks.LATTICE_QUERIES` points. `cdf` returns the probability of `cdf_with_error`, so the two can't differ. They don't use `_Blocks.CDF_QUERY` tiles. Measured at d = 2 and d = 20 (ρ = 0.5, ν = 4, 1,000 points drawn from the model, reference laptop):
    - A `mvt_cdf` call per `_Blocks.CDF_QUERY` tile was bit-for-bit equal too, but its compiled temporary memory differed between one tile and sixteen (44.2 MB against 43.2 MB at d = 2: XLA removes a loop of one trip, and the integration's buffers are then laid out differently), and each tile computed the opening stages' radial factors again.
    - Converting every point first and calling `mvt_cdf` once holds the (M, d) limits, so its temporary memory grows with M (15 kB from 64 to 1,024 points at d = 2).
    - The chosen structure has the same temporary memory at 64 and 1,024 points (44.2 MB at d = 2), shares the radial factors across the call, and gives the same bits as converting first. Under the three-stage rule first chosen, on the quiet laptop: 12.5 s for `cdf` or `cdf_with_error` at d = 20 against 12.2 s, largest error estimate 9.6e-5. Under two stages, timed next to three while another job ran on the laptop: 14.1 s against 21.3 s at d = 20 (the fastest run seen was 9.1 s), 1.7 s against 2.4 s at d = 5 and 0.58 s against 0.64 s at d = 2, with largest error estimates of 1.0e-4, 8.5e-5 and 7.3e-5. That ratio puts d = 20 at about 9 s on the quiet laptop; the benchmark's copula phase is what confirms it.
- **Rationale:** the radial transform moves every expensive inverse (χ) out of the per-query loop. The per-query cost is N × d normal CDF and `ndtri` evaluations.
- **Reference:**
  - for d = 2 and integer ν, the Dunnett & Sobel (1954) closed form;
  - otherwise `scipy.stats.multivariate_t(...).cdf` with `maxpts` raised and a fixed `random_state` (it has no `abseps` argument; only the normal's CDF does), with a tolerance comment noting the reference's own error;
  - the comonotone limit ρ → 1, which tends to the univariate t CDF at min(b).
- **Risk:** SC-011's 1,000 t CDFs at d = 20 in 10 s depends on the queries. With two stages in a row `mvt_cdf` takes 8.1 s at ρ = 0.5, and the model's `cdf` about 9 s by the ratio measured above, which the benchmark's copula phase has to confirm on a quiet laptop. At ρ = 0.95 it is missed: about 0.6 of the three-stage rule's 36.3 s, from one paired run.

## R13. Marginal entries, certification, and support checks

- **Decision:**
  - **Entries:** each column entry is a `MetalogParameters` (fitted with `fit` from `MetalogInputData.from_values(column, DEFAULT_Y, precomputed_quantiles=False)`: the column's empirical quantiles at the library's 105 default probability levels, the same raw-sample path the library documents), an `SPTMetalogParameters` (fitted with `fit_spt_metalog` on the same column), or a fitted `MetalogBase`, used unchanged. A single entry broadcasts to all columns.
  - **Certification:** every marginal must pass the library's feasibility certificate (Principle II), or `fit_copula` raises naming the column. `loads` re-verifies.
  - **Unpadded fits:** fits run on the unpadded column (the true n rows).
  - **Minimum rows:** at least `num_terms` rows per fitted column, and at least 2 rows for the ranks. n is static from the input shape, so `fit_copula` checks this when it is traced and raises `ValueError` naming the column. `jnp.quantile` would accept fewer rows and silently interpolate.
  - **Support check:** for a supplied pre-fitted marginal, data outside its support fails through `assert_condition`, naming the column (FR-010).
  - **Constant columns (FR-010):** a column whose values are all equal is rejected for both families, whether its marginal is fitted or supplied. The check is max(column) == min(column) over the true n rows, a value check, so it fails through `assert_condition` naming the column, and surfaces through checkify under a transform (R16). It runs before the ranks and tau-b, so tau-b's 0/0 is never evaluated. Max and min involve no rounding, so a batch slice and a single fit always agree on it. A single row is constant in every column, but the n < 2 shape check fires first. The check isn't repeated at load: FR-026 names what load validates again, and a saved file holds no data values.
- **Rationale:** there's no duplicated marginal logic (Principle I). Supplied marginals cover the "long univariate history" use case.

## R14. Random streams keyed by stable variable IDs (Principle V)

- **Decision:**
  - **IDs:** `fit_copula` requires `variable_ids`, d distinct non-negative integers (a list, a tuple or an integer array), stored as an int64 leaf array and serialized. `row_stream_id` (empirical beta only) defaults to max(ids) + 1, must be non-negative, and must not collide with the IDs.
  - **Validation, at fit and at load (FR-018, FR-026):** one private function checks that the IDs are distinct and non-negative, and that `row_stream_id` is non-negative and equals none of them. `fit_copula` and `loads` both call it, so a hand-edited file fails with the same `ValueError` as a bad call. Under a transform the same check surfaces through checkify (R16).
  - **HDR:** variable j uses `prng_params.replace(variable=ids[j])`, and draw i uses trial `trial + i` (through `_hdr_uniforms`).
  - **jax.random:** variable j uses `_jax_uniforms(jax.random.fold_in(PRNGKey(seed), ids[j]), size)`.
  - **Clamping:** all uniforms are clamped to [`_UniformClamp.EPS`, 1 − EPS] with EPS = 2⁻⁵³, before any quantile transform.
  - **Conditional sampling (FR-021):** the same streams. Each non-`EQUAL` variable draws from its ID's stream, the row choice draws from the row stream, and an `EQUAL` variable draws nothing.
  - **Adding a variable:** the others' uniform streams don't move. The samples can, because the dependence is refitted, and because the default `row_stream_id` moves when the new ID is the largest. A user who needs fixed row choices passes `row_stream_id`.
  - **Reordering only (same data, IDs and row stream ID):**
    - **Both families:** every uniform stream is unchanged.
    - **Empirical beta:** the joint samples are also bit-for-bit the same, with the columns permuted. Three design rules make that true. The row is ⌊u_row·n⌋, which involves no sum over variables. Each variable's value depends only on its own rank, uniform and marginal (R6). And each column's marginal is fitted by its own call, never stacked with other columns, so its coefficients don't depend on its position.
    - **Student-t:** the samples may change (R10).
    - **Conditional samples:** the guarantee above is for the joint model's `rvs` and `copula_rvs` only, as FR-018 states. For a conditioned scenario of either family, only the uniform streams are guaranteed. A conditioned scenario's row weights are sums over variables in column order, so reordering can move a weight by a rounding error, and with it, rarely, a row choice. Bit-for-bit equality isn't promised there, and the conditional `rvs` docstring says so.
- **Rationale:** adding, removing or reordering variables leaves each variable's stream unchanged. The IDs are leaves, so a new set of IDs doesn't recompile.
- **Alternatives considered:**
  - `variable + j`: keyed by position, which violates Principle V.
  - Optional IDs with a positional default: still keyed by position.
  - Hashed names: they add hashing and can collide.

## R15. JSON format

- **Decision:** a versioned envelope, detailed in [contracts/json-format.md](contracts/json-format.md).
  - **Marginals:** each is embedded as `json.loads(marginal.dumps())` with a `"type"` tag (`Metalog` or `SPTMetalog`), so it stays in the existing format.
  - **Empirical beta:** stores ranks without padding, plus n. Padding is rebuilt from the current Enum on load.
  - **Student-t:** stores ρ, ν, `df_method` and `projected`.
  - **Conditionals:** store the parent plus modes, lower and upper, with ±∞ written as `null`.
  - **Batched models and batched scenarios** can't be serialized (they raise `ValueError`), and the raw data is never stored.
  - **Loading validates again (FR-026):** the variable IDs and row stream ID by the rules of R14, and a scenario's conditions by the rules of R7, each with the error the original call would raise. An empirical beta model's ranks are checked by the model's constructor, which the fit and the load both go through: `num_rows` rows of d finite values, each a multiple of ½ from 1 to n, each column summing to n(n + 1)/2. A file that fails raises `ValueError`, so a hand-edited file can't load as an invalid model. A mode that isn't a `ConditionMode` value is rejected the same way, at `condition()` and at load.
  - **The 1e-300 limit is documented behavior, not a tuning constant (FR-028).** It lives in `_Floors` so the code has no bare literal, and it can only go down: raising it could make a saved scenario fail to load, which is a breaking change.
  - **The eigenvalue floor is documented behavior too (FR-028).** Load checks a Student-t `correlation` against `_Floors.EIGENVALUE` (R8), as Principle II requires, so a later release that raised the floor could reject a model this one saved. Like the 1e-300 limit, it lives in `_Floors` and can only go down.
- **Rationale:** FR-026–FR-028 and Principle VII. Using `null` for infinities keeps the JSON standard.

## R16. Transforms and batching

- **Decision:**
  - **Model methods** (`logpdf`, `pdf`, `cdf`, `rvs`, `condition` and the conditional methods) are pure JAX on pytree models. They work under `jax.jit`, and under `jax.vmap` over a batched model (leaves with a leading B axis) or over conditioning arrays.
  - **Batch equality (FR-011, SC-006):** a batched fit gives copula parameters (ranks, ρ, ν) identical to individual fits, because they don't depend on the marginal solver. Marginal coefficients agree to within 1e-7 of the largest coefficient, the existing Feasible solver's tolerance across batch sizes.
  - **Compilation scope (FR-012):** only the data-driven row count is padded. The number of query points, the sample size, the batch size B, the number K of conditions in a batch and d are chosen by the caller, and may compile anew, as elsewhere in the library. So may the caller's other choices that FR-012 lists, which include the random source (`rvs` dispatches on the type of `prng_params`) and each column's marginal entry kind (a different pytree structure). The docstrings say which arguments do. The per-column marginal fits follow the existing library: their quantile step (a sort of the n values) compiles once per distinct n, while the regression on the 105 quantiles doesn't depend on n. The short eager steps that read the unpadded (n, d) data before it is padded (the finite and constant-column checks, the column slices, a supplied marginal's support check, the padding itself) also compile once per distinct n. Here the data does extend a compiled shape, so this is an exception to Principle IV. It's recorded and justified in plan.md § Complexity Tracking, with the alternatives that were rejected. SC-007 covers the copula's own kernels (ranks, tau-b, density, CDF, sampling), which compile once per padded band.
  - **Working memory (FR-015):** every evaluator, in both families, runs its marginal conversions and its kernel through fixed-size query tiles (`_Blocks.QUERY`, or `_Blocks.CDF_QUERY` for CDFs); the Student-t joint and copula CDFs use the integration's tiles, `_Blocks.LATTICE_QUERIES` (R12). When the tile size doesn't divide the query count, the last tile ends at the last point, overlapping the one before; nothing is padded, except that fewer points than one tile are edge-padded to one tile. So no temporary grows with the number of query points. That includes the Student-t density and both families' conditional evaluators, whose kernels don't depend on n. Tests: tasks.md T021, T043, T058, T059 and T074.
  - **`fit_copula`** takes (B, n, d) directly and returns a batched model. On a direct call the batch is the 2-D path under `jax.vmap`, in two steps: `jax.vmap` of the marginal step (`_dataset_marginals`: the finite and constant-column checks, a supplied marginal's support check, and each column's fit and certificate), then `jax.vmap` of the copula step (`_copula_model`: the padding, ranks, tau-b, Higham and the ν grid). Inside a transform the batch is `lax.map` of the 2-D fit, one dataset after another (below). Each column's marginal is fitted by the existing single-variable `fit` or `fit_spt_metalog`, as in a 2-D fit: the marginals don't go through `fit_grid` or its batched solver, `solve_batch`. Feasibility certification runs where the existing marginal fit runs it, with no new host-only steps.
  - **A batched fit is all or nothing (FR-011, Principle II).** The model has no per-dataset validity flag, so a batch can't mark an invalid fit the way `fit_grid` does: it fails as a whole, with the error the failing dataset gives alone, and no partly valid batch is returned.
    - **On a direct call:** the vmapped marginal step raises one checkify error if any dataset fails a check or a certificate. The datasets are then checked and their marginals fitted alone, in order, and the first that fails raises the error it gives alone, of the same type and with the same message. Only a failed batch pays for that second pass. If no dataset fails alone (the vmapped solver rounds differently from one dataset, so a fit on the edge of its certificate can fail only in the batch), the batch's own error is raised. The copula step runs only once every marginal has passed, and the data can't fail it then: they are finite and no column is constant.
    - **Inside a transform:** `lax.map` runs `checkify.checkify` of the 2-D fit on each dataset in turn, and one `checkify.check_error` after the map gives the caller's `checkify.checkify` one error for the batch, with the failing dataset's message. The datasets are fitted one after another, not vmapped, because `checkify` can't functionalize a `jax.vmap` of a `lax.while_loop`, and the Feasible and Lasso marginal fits are such loops.
  - **`fit_copula` under `jax.jit` and `jax.vmap` (decided 2026-12-09): required, not exempt.** The existing fitting path isn't exempt either. `fit` routes its checks through `assert_condition` and `checkify` (`assert_fitted`, `_assert_lasso_solved`). `fit_spt_metalog` is tested under `checkify.checkify(jax.jit(...))` and `jax.vmap`. `best_feasible_fit` and `check_feasibility` work under both, as Principle IV requires of `metalog_jax.feasibility`. So:
    - **jit:** `checkify.checkify(jax.jit(fit_copula, static_argnames=("family",)))` must give the same model as an eager call. Marginal entries pass as pytrees, so their static fields stay static. A `df` or `row_stream_id` of `None` selects a code path at trace time, and a given value is traced. Shape checks (`data.ndim`, d, the lengths of `marginals` and `variable_ids`) are static and raise `ValueError` at trace time. Value checks on traced leaves (distinct, non-negative IDs, `row_stream_id` collisions, non-finite data, support) use `assert_condition(..., error=ValueError)` where the contract says `ValueError`: `ValueError` eagerly, a checkify error under transforms.
    - **vmap:** `jax.vmap(fit_copula)` over the data argument, with marginal entries and IDs broadcast, must equal the per-dataset fits and the (B, n, d) path.
    - **Feasible:** every step is fixed-shape JAX: sorts, cumulative sums and scatters (R4, R5), `lax.cond` for Higham (R8), the mapped ν grid (R9), and the existing marginal fits and certificate. Nothing needs a host round trip, so this isn't a CRITICAL gap.
    - **Compilation under an outer `jax.jit`:** n_pad comes from the static input shape, so a new n retraces the caller's jitted function, as any input-shape change does. The copula kernels inside still compile once per n_pad band, which is what SC-007 measures on eager calls.
    - **Tests:** tasks.md T022 (empirical beta) and T058 (Student-t).
  - **`condition`** takes a batch of conditions directly (R7): (K, d) on one model, and (d,) or (B, d) on a batched model.
  - **Sampling over seeds and HDR coordinates (FR-016):** the seed and the HDR coordinates are leaves of `rv_params`, so `jax.vmap` of `rvs` over them works, with `size` static. Each batched result is identical to sampling with that seed alone (R22).
  - **Methods of a batched model or scenario** are called through `jax.vmap` over the object, as they are for the marginal library's batched fits. Only `fit_copula` and `condition` take a batch axis directly.
  - **Value checks** use `assert_condition`, so they're checkify-compatible: an ordinary exception on a direct call, and a checkify error under `jax.jit` or `jax.vmap` (FR-025). A rejected call never returns a result.
- **Rationale:** it meets "metalog_jax.copula MUST vmap over datasets" (Principle IV) on a direct call, fits each column of a batch with the same marginal fit as a 2-D fit, and keeps fitting's transform support identical to the existing marginal fit's. Inside a transform the batch is mapped instead, which is the one way `checkify` takes the marginal fits' loops.

## R17. Tuning Enums (all `@unique`, documented, read through `.value`)

| Enum | Members (current values; tuned and recorded in their PR) |
|---|---|
| `_RankPadding` | `MIN_ROWS = 64` |
| `_Blocks` | `QUERY = 256`, `ROW = 4096`, `CDF_QUERY = 64`, `TAU_PAIRS = 32`, `SPECIAL_FUNCTION = 128` (points per tile of the inverse beta and gamma, so a lone point matches the same point among others in one call to the last bit, with the barrier R22 describes in the inverse beta's start; under a caller's `jax.vmap` the samplers keep that by mapping each member alone, R22), `LATTICE_POINTS = 2048` (the most lattice points per block of the multivariate t CDF's later stages, R12), `LATTICE_OPENING_POINTS = 512` (the same for its first two stages), `LATTICE_QUERIES = 8` (queries per tile of the multivariate t CDF) |
| `_RankLattice` | `WINDOW = 24` (window length = WINDOW × √n_pad lattice points, capped at the lattice) |
| `_InverseBeta` | `HALLEY_STEPS = 8`, `BISECTION_FALLBACK = 64`, `CONVERGED_STEP = 1e-12` (largest last Halley step in log x that counts as converged), `CONTINUED_FRACTION_TERMS = 300` (terms of the forward I_x(a, b)), `ASYMPTOTIC_MIN_LARGE_SHAPE = 15.0` and `ASYMPTOTIC_MAX_SMALL_SHAPE = 1.0` (where x ≥ ½, one shape is at least 15 and the other at most 1, the forward function uses BGRAT, not the continued fraction), `ASYMPTOTIC_TERMS = 30` (BGRAT terms), `ASYMPTOTIC_GAMMA_TERMS = 80` (terms of the incomplete gamma inside BGRAT) |
| `_InverseGamma` | `HALLEY_STEPS = 8`, `BISECTION_FALLBACK = 64`, `CONVERGED_STEP = 1e-12`, `FORWARD_TERMS = 3000` (terms of the forward P(a, x); about 9·√a are needed near x = a) |
| `_StirlingSeries` | `MIN_ARGUMENT = 10.0` (from here up, log Γ uses the Stirling series; below, `lgamma`) |
| `_ConditionalPpf` | `NEWTON_STEPS = 8` (bracketed, with a bisection step whenever Newton leaves the bracket) |
| `_DfGrid` | `VALUES = (2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100)` |
| `_Higham` | `ITERATIONS = 100` |
| `_Floors` | `EIGENVALUE = 1e-10`, `LOG_INTERVAL_PROBABILITY = log(1e-300)` |
| `_UniformClamp` | `EPS = 2**-53` |
| `_MvtCdf` | `FIRST_STAGE_POINTS = 1024`, `STAGE_GROWTH = (1.5, 2.0)` (stages end at 1, 1.5, 2, 3, 4, 6, ... times the first), `MAX_POINTS = 131072`, `ERROR_TARGET = 1e-4`, `CONFIRMING_STAGES = 1` (a query stops once its error estimate has been within the target at this stage and the one after it: two in a row), `SHIFTS = 10`, `SHIFT_SEED = 0`, `ERROR_MULTIPLIER = 3.0` (R12) |

## R18. Performance and benchmarks

- **Decision:** add a `copula` phase to the benchmark harness, at n ∈ {1,000, 10,000, 100,000} and d ∈ {2, 5, 20}. It covers every operation SC-011 limits, for both families unless noted:
  - fit, one dataset (B = 1);
  - `rvs` with 10,000 draws;
  - `logpdf` at 10,000 points;
  - `condition` (setup);
  - conditional `rvs` with 10,000 draws;
  - conditional `ppf` on a (1,000, d) array;
  - `cdf` at 1,000 points, and for Student-t `cdf_with_error`, to confirm the 1e-4.
- **Harness changes:** the phase goes into `benchmarks/cpu/plan.json` and `benchmarks/gpu/plan.json`, because the harness's own test needs every CPU phase to be a GPU phase too, and each plan's shares are rebalanced to sum to 1. `benchmarks/gpu/run.py` gets a handler for the phase in its phase table, `benchmarks/gpu/measure.py` gets a `copula` measurement kind, and `tests/gpu_benchmark/test_run.py` covers both. All of it lands with the first copula measurements, in PR 2.
- **Conditions used:** empirical beta: one `EQUAL`, one `INTERVAL` (above the variable's 90th percentile) and the rest `FREE`. Student-t: one `EQUAL` and the rest `FREE`.
- **Protocol (SC-011):** the harness's own. One first run, whose time and compile time are reported and not limited, then up to 3 timed runs, and the fastest counts. The limit is 10 s for each operation at n = 100,000 and d = 20, on the reference laptop (Apple M3, 8 cores, 8 GB) or a comparable machine. The harness gives each phase a share of a time budget and skips what doesn't fit, so a skipped line counts as not measured: the run is repeated with a larger `--minutes`, or with a scratch plan that holds only the copula phase.
- **Not limited:** batched fits (B > 1) and GPU runs. The phase times one batched fit, the GPU plan holds the same phase, and both are reported only.
- **Existing phases (SC-008):** each PR that touches fitting, sampling or density reports `development` against the branch on the same machine. The comparison is measurement by measurement: the same phase, method and sizes, for each measurement both runs reached, on its steady time. A measurement more than 5% slower is run again, and counts as a slowdown only if the second run is over too. An existing phase that reaches fewer sizes because the copula phase takes a share of the budget isn't a slowdown.
- **Expected times at n = 100,000 and d = 20**, from the measured costs above:

  | Operation | Empirical beta | Student-t |
  |---|---|---|
  | fit | ranks and d marginal fits: about 1 s | **risk:** the ν grid (R9) |
  | `rvs`, 10,000 | about 3.5 s | about 3.5 s |
  | `logpdf`, 10,000 | about 1.5 s, plus the marginals | about 3.5 s |
  | `condition` | under 1 s | under 1 s |
  | conditional `rvs`, 10,000 | about 4.5 s | about 3.5 s |
  | conditional `ppf`, (1,000, 20) | **risk:** about 13 s before mitigation (R7) | under 1 s (closed form) |
  | `cdf`, 1,000 | about 3 s (R21) | **risk:** set by the lattice size (R12) |

- **Known risks:** the conditional `ppf` (R7), the ν grid (R9) and the t CDF at d = 20 (R12). Mitigations are listed with each.

## R19. Test references and invariants (summary)

- **Unit tests:** the NumPy reference (R6, R7); the scipy special functions (R1–R3); `kendalltau` (R4); `multivariate_t` (R8, R10–R12); Dunnett–Sobel (R12).
- **Property tests:**
  - copula samples have uniform margins on data without ties (with ties the empirical beta margins are only close to uniform, R6);
  - joint sample margins pass KS against their marginals;
  - τ is invariant under strictly increasing transforms;
  - self-fit recovers parameters;
  - padded and unpadded outputs match, within the tolerances table (R22);
  - conditioned samples satisfy their conditions;
  - JSON round trips;
  - each variable's stream is unchanged when another variable is added;
  - reordering the variables permutes an empirical beta model's sample columns bit for bit, and leaves both families' uniform streams unchanged;
  - a scenario with every mode `FREE`, or with whole-line intervals, equals the unconditional model;
  - a batch of conditions equals the conditions taken one at a time.
- **Tail and boundary tests (unit):**
  - an `EQUAL` value on a bound is rejected, and the same bound is accepted as an interval end;
  - conditional quantiles (at p from 0.001 to 0.999) and CDFs under upper-tail and lower-tail intervals with P from 1e-2 down to 1e-12 meet the relative 1e-8 and the 1e-10, and quantiles at p = 1e-6 and 1 − 1e-6 stay finite, inside the interval and ordered;
  - P between 1e-12 and 1e-300 gives valid results, and below 1e-300 is rejected;
  - the t CDF of a point alone is bit-for-bit the t CDF of that point inside a batch;
  - a file with duplicate or negative IDs, or a row stream ID that is negative or equal to a variable ID, fails to load with `ValueError`, and `fit_copula` rejects the same inputs with the same error;
  - a file whose ranks aren't `num_rows` rows of d finite multiples of ½ from 1 to n, or whose columns don't sum to n(n + 1)/2, fails to load with `ValueError`;
  - a mode that isn't a `ConditionMode` value is rejected at `condition()` and at load, and condition arrays of the wrong shape raise `ValueError` when traced;
  - a constant column is rejected for both families, with a fitted and with a supplied marginal, the message names the column, and a batch with one such dataset fails as a whole (R13);
  - reordering the variables leaves a conditioned scenario's uniform streams unchanged for both families (bit-for-bit conditional samples aren't asserted, R14).
- **Coverage across the matrix:** both families × 4 boundedness types × {Feasible, OLS, Lasso} × both term orders × d ∈ {2, 4} × {independent, +0.8, −0.6} dependence, using fixed-shape Hypothesis strategies. The conditional tests run each supported mode on each of the 4 boundedness types, as the conditioned variable and as the queried one (SC-002).
- **Tolerances:** the number for each kind of result is in contracts/python-api.md § Tolerances. The special functions' and the lattice's own tolerances are in R1–R3 and R21.

## R20. Logit-scale evaluation between the marginals and the copula

- **Problem:** a probability near 1 has only about 1e-16 of absolute precision. At u = 1 − 1e-12 that's a relative 1e-4 on the tail mass 1 − u. FR-023 asks for a relative 1e-8 on conditional quantiles when the interval probability is as small as 1e-12, and a condition such as "cost > its 1-in-10¹² level" lives exactly there. Passing u between the marginal and the copula can't meet it, in the upper tail only.
- **Decision:** the copula and the marginals exchange **logits**, t = logit(u).
  - **From a value to the copula:** t = `MetalogBase._checked_cdf_logit(x)`, which already exists and backs `cdf` and `sf`.
  - **From the copula to a value:** two private methods are added to `MetalogBase` in `metalog_jax/base/core.py`, with their tests in the marginal library's own test module:
    - `_ppf_logit(t)`: the quantile at sigmoid(t), which is `_from_unbounded(_unbounded_ppf_at_logit(mu, s, t))`;
    - `_logpdf_logit(t)`: the log density at that quantile, log_sigmoid(t) + log_sigmoid(−t) − log(dM/dt) − log(dX/dM).
  - **Inside the copula:** log u = log_sigmoid(t) and log(1 − u) = log_sigmoid(−t). The beta and t inverses return both x and 1 − x (R1, R2), so a copula uniform becomes a logit without rounding.
  - **Public copula-scale methods** (`copula_logpdf`, `copula_cdf`, `copula_rvs`) still take and return u. They convert at the edge, and their tail precision is that of the u they're given.
  - **The safe range (FR-019):** stream uniforms are clamped to [`_UniformClamp.EPS`, 1 − EPS] as before (R14). Copula-scale logits are clamped to ±logit(EPS), the same range, before the marginal quantile, so no sample is infinite. For an `INTERVAL` variable of a conditioned scenario, the range widens to [min(−logit(EPS), lower logit), max(logit(EPS), upper logit)], capped at ±`_LogitScale.BOUND`: a tail interval below about 1e-16 lies entirely past ±logit(EPS), so the plain clamp would push every sample out of it, against FR-021 and FR-023. `FREE` variables keep ±logit(EPS), and `EQUAL` variables draw nothing. Inside the range nothing is rounded. The clamp sits on the way from the copula to a value, so it covers samples and conditional quantiles alike. It doesn't touch interval bounds or the points a CDF or density is evaluated at, which arrive from the marginal as logits of any size. That's why FR-023 states its quantile tolerance for p from 0.001 to 0.999 (R7).
- **Constitution:** Principle I says a change the copula needs in the marginal code goes into the module that owns it, with that module's tests. These two methods are additions: no existing name, default or result changes, and no existing path calls them, so `_density_mode`, `cdf` and `isf` are untouched. They ship in PR 1.
- **Alternatives considered:**
  - Passing the pair (u, 1 − u) from the public `cdf` and `sf`: two bisections for each value, and still no accurate way back, because `isf` is `ppf(1 − q)`.
  - Making `isf` accurate in the tail: it would change an existing method's results, which Principle I forbids in this feature.
  - Public `cdf_logit` and `ppf_logit` methods: a wider public API than this feature needs. They can be published later without a break.
- **Reference:**
  - in the interior, `_ppf_logit(logit(y))` against `ppf(y)` and `_logpdf_logit(logit(y))` against `logpdf(y)`, for all four boundedness types and both term orders;
  - in the tails, where y itself rounds, a NumPy evaluation of the paper's quantile function at the logit (Keelin 2016), and the round trip `_cdf_logit(_ppf_logit(t))` = t for |t| up to 600, where the value doesn't round to a finite bound (below).
- **Round-trip limit near a finite bound:** `_cdf_logit` recovers t from the value x, so it can't recover more than x holds. x has the float64 spacing of the numbers around it.
  - **Holds:** with no bound in that tail (UNBOUNDED, and the open side of the semi-bounded types), and where x approaches a bound at 0, because x keeps its relative precision near 0.
  - **Saturates:** where x approaches a nonzero bound B, such as BOUNDED's upper bound 1 on [0, 1]. Near B, x − B is known only to about |B|·2⁻⁵³, half the spacing of float64 numbers near B. The recovered t is off by that amount divided by dx/dt. Once the distance to B falls below it, x rounds to B, and `_cdf_logit` returns ±∞. On [0, 1] the measured round-trip error reached 1e-3 near the upper bound.
  - **Why it stays:** the loss is in the value, whatever computed it. The copula doesn't need this round trip: it takes logits from `_checked_cdf_logit` on values the caller gives, and sends logits to `_ppf_logit`. Nothing changes in the algorithm.
  - **Tests:** the bounds sit at 0, with BOUNDED on [0, 1], so the tails test the logit evaluation rather than the rounding next to a bound. BOUNDED's round trip is checked for t from −600 to 0, where x approaches 0.

## R21. Rank-lattice evaluation of the beta mixture

- **Problem:** the empirical beta joint CDF, the interval masses and the conditional CDF all need I_u(R_ik, n + 1 − R_ik) for every row i at a query u. With `betainc` at about 1.3 µs, that's 0.13 s per query and variable at n = 100,000 (measured costs, above).
- **Decision:**
  - **The lattice:** average ranks are multiples of ½, so column k's beta parameters lie on a lattice: a = h/2 and b = n + 1 − a, for h = 2, …, 2n. Rows with equal ranks share one lattice point.
  - **The chain:** neighbours two lattice points apart are linked by I_u(a, b) = I_u(a + 1, b − 1) + T_a(u), with T_a(u) = u^a·(1 − u)^(b−1) / (a·B(a, b)) (DLMF §8.17(iv)). So I_u at a lattice point is a sum of the terms T above it, and 1 − I_u is a sum of the terms below it. Both are sums of positive numbers, so both keep their relative accuracy however small they are. There are two interleaved chains: integer ranks, where the terms are binomial probabilities, and half-integer ranks, which exist only when there are ties.
  - **Chain ends:** the integer chain ends exactly (I_u(n, 1) = uⁿ, and 1 − I_u(1, n) = (1 − u)ⁿ). The half-integer chain needs two `betainc` calls per query and variable, I_u(n + ½, ½) and I_u(3⁄2, n − ½).
  - **The window:** a Beta(a, b) with a + b = n + 1 is sub-Gaussian with variance proxy 1/(4(n + 2)) (Marchal & Arbel 2017). Lattice points further than about 6/√n from u, on the rank/(n + 1) scale, have I_u within 1e-30 of 0 or 1. So only a fixed-size window around u is evaluated: `_RankLattice.WINDOW` × √n_pad lattice points, taken with `lax.dynamic_slice`. Below the window I_u is 1, and above it 0.
  - **Per-model constants:** log a + betaln(a, b) over the lattice, computed once at fit and rebuilt at load.
  - **Uses:**
    - **Joint CDF (R6):** one chain per query point and variable, then each row gathers its d factors by lattice index and multiplies them.
    - **Interval masses (R7):** one chain per interval bound, gathered to rows. This chain runs over the whole lattice in log space (a cumulative logsumexp of the log terms), not over a window: the scenario's row weights are compared row by row on the log scale, and a row whose rank lies past a window would read a mass of exactly 0, or keep only the window's absolute 1e-30. It's built once per condition, at 2·n_pad log terms per bound and variable, and the scenario's lattice weights are already that size.
    - **Conditional CDF and quantile (R7):** the scenario stores, for each variable, the cumulative conditional weight along the lattice. G_k(u) is the cumulative weight below the window plus the dot product of the window's weights with the chain. The chain terms times a/u are the beta densities, which is the Newton derivative. As built:
      - **Summation by parts:** the weighted sum of I_u over the window is the sum of each chain term times the weights' running sum along its chain, plus the chain's top term times the window's total weight; the weighted sum of 1 − I_u uses the exclusive reverse running sum the same way. One pass over the terms then gives both sums, the slope Σ W·T·a·(1 − u) and the curvature Σ W·T·a·(1 − u)·(a − (n + 1)u), with no per-point cumulative sums of the chain.
      - **Small side:** with A(x) = Σ W·I_x and B(x) = Σ W·(1 − I_x), an `INTERVAL` variable's G_k is A(u) − A(lo) or B(lo) − B(u), and 1 − G_k is A(hi) − A(u) or B(u) − B(hi). Each is taken from the form whose end term is smaller, then G_k and 1 − G_k are divided by their sum. What's left is cancellation of about eps/P when the weights are far from uniform and P is small in the middle of the line.
      - **The top of the window:** the weight above a window that reaches the lattice's top is set to exactly 0. The stored total minus the cumulative weight at the window's end is off by an ulp of the total, which at a 1e-12 tail was a relative 1e-4 error.
  - **Memory:** the per-variable cumulative weights are d × 2·n_pad floats, about 42 MB at n_pad = 131,072 and d = 20. They're cached leaves of the scenario, never serialized. A batch of K conditions holds K of them, and the `condition` docstring says so.
  - **Working memory (FR-015):** one chain holds a window of `_RankLattice.WINDOW` × √n_pad points, so a CDF or conditional-quantile tile holds `_Blocks.CDF_QUERY` × d windows: about 89 MB at n_pad = 131,072 and d = 20. It doesn't grow with the number of query points, and it grows with √n_pad, which FR-015 allows for these kernels. Test: the compiled kernel's temporary memory is the same at 2¹⁰ and 2¹⁴ query points, and at n_pad = 2¹⁶ it's at most 4 times its size at 2¹².
- **Rationale:** a chain costs about 85 µs against 0.13 s. It's exact: the recurrence is an identity, and the window drops terms below 1e-30.
- **Prototype (2026-12-10):** a throwaway JAX version at n = 100,000 agreed with `scipy.special.betainc` and `betaincc` to a relative 2e-12 wherever the window covered the chain, on integer and half-integer ranks, and gave the timings above. Its handling of the lattice ends was wrong, and that's left to PR 2. **Tolerance:** the tests hold the chain to a relative 1e-10 against `betainc` and `betaincc`, plus an absolute 1e-30 for what the window drops: 2e-12 was a measurement, not a tolerance, and at n_pad = 131,072 a chain term's exponent has parts near 1e5 in magnitude, where the float64 spacing puts its floor near 1e-11 relative (this implementation measured 2.2e-11 at n = 1e5 and 131,072).
- **Reference:** `scipy.special.betainc` and `betaincc` at every lattice point, for u from 1e-12 to 1 − 1e-12 (given as logits), with and without ties, at n_pad ∈ {64, 4,096, 131,072}; and the NumPy reference's joint CDF and conditional CDF, which use `betainc` row by row.
- **Alternatives considered:**
  - `betainc` for every row: exact, and 2 to 4 orders of magnitude over SC-011.
  - A table of G_k on a fixed grid, with interpolation: fast, and not exact (FR-023).
  - A faster `betainc`: still one call per row, about 10⁹ calls for the joint CDF.

## R22. What "identical" covers, and how batches keep it

- **Scope (FR-007):** "identical", "deterministic" and "exactly" mean bit-for-bit equal on the same backend (CPU or GPU), platform and library versions. Across backends or versions, results agree within the documented tolerances. Tests assert bit equality with `numpy.testing.assert_array_equal`, and run on one backend at a time. The docstrings state the scope wherever they promise identical results.
- **Where bit equality is promised:**
  - repeated fits of the same data, and a save and reload (FR-007, FR-026);
  - copula parameters of a batched fit against single fits (FR-011): ranks, tau-b and ρ come from sorts and integer counts, and ν from an argmax;
  - a t CDF point alone against the same point in a batch (FR-024);
  - each member of a caller's `jax.vmap` batch of samples against the same call alone (FR-016): `rvs`, `copula_rvs` and a scenario's `rvs`, batched over seeds, HDR coordinates, or a batched model or scenario, outside a derivative (see "Decision, for sampling under `jax.vmap`");
  - jax.random against HDR, when both are fed the same uniforms (FR-017);
  - empirical beta joint samples under a reordering of the variables (R14).
- **Where only a tolerance is promised:** marginal coefficients of a batched fit (1e-7 of the largest coefficient, the existing Feasible solver's tolerance), outputs that depend on them, and batched conditions (FR-022: "match"). Padded against unpadded evaluation, tiled against untiled, and a file reloaded after a tuning Enum changed (FR-028) are held to the tolerances table too: a new padding changes the shapes that sums reduce over and the size of the rank-lattice window (R21). So are samples drawn inside a derivative, batched or not (below).
- **Decision, for sums:** a sum's rounding can depend on the shape XLA reduces over. Every reduction that a bit-equality promise covers runs through a tile of fixed size (`_Blocks`). Query and row tiles aren't padded: when the tile size doesn't divide the input, the last tile ends at the last item, overlapping the one before, so a kernel must work point by point, and only queries fewer than one tile are edge-padded to one tile. Tau pairs and special-function points are padded to a whole tile with valid values. A point then goes through the same compiled kernel, with the same shape, whether it arrives alone or among other points in one call. Within one call, elementwise steps (the special functions' fixed iterations, the marginal quantiles) don't depend on their neighbours, nor on their place in the tile. That took one fix: XLA:CPU builds 4-wide float64 loop bodies, which arm64 splits into two NEON halves, and in the inverse beta's fused start LLVM contracted a multiply and a subtraction into an FMA in one half only, so a point's last bits depended on its place modulo four. A `lax.optimization_barrier` in `_beta_start` cuts that fusion, and `test_special` checks 4,096 general-shape points rolled by one to three places, and 512 of them alone, bit for bit. Under a caller's `jax.vmap` they can, because the tile's shape changes (next decision). The Student-t CDFs use the integration's own tiles, `_Blocks.LATTICE_QUERIES`, for their conversions too, not `_Blocks.CDF_QUERY` (R12).
- **Decision, for sampling under `jax.vmap` (FR-016):** fixed tiles don't keep a caller's batch bit-equal. `jax.vmap` adds the batch axis to every array inside the sampler, so the inverse beta's tile of `_Blocks.SPECIAL_FUNCTION` points becomes a (B, `SPECIAL_FUNCTION`) block. XLA optimizes the fused inverse-beta kernel differently by shape, and under a plain `jax.vmap` at B = 4 about 1 empirical beta sample in 100 came out a few ulps from the member sampled alone. So the three sampling entry points, `_sample_values`, `_sample_uniforms` and `_conditional_sample_values`, carry their own batching rule, `_each_member_alone` in `metalog_jax/copula/base.py`. It's a `jax.custom_batching.custom_vmap` whose rule (`_map_members`) runs `lax.map` over the batch, so each member goes through the sampler with the shapes it has alone. Whatever is batched is mapped: the seed, the HDR coordinates, or the leaves of a batched model or scenario. A call outside `jax.vmap` runs the sampler as it is.
  - **What is bit-equal:** each member of a caller's `jax.vmap` batch of `rvs`, `copula_rvs` or a scenario's `rvs` equals the same call made alone, bit for bit on one backend. Tests: `test_sampling` (one coordinate or every HDR coordinate batched, and four slices of 500 draws, the batch that failed under a plain `jax.vmap`, joint and conditional, both families), `test_fit` (`copula_rvs` of a batched model against each single fit) and `test_empirical_beta_conditional` (a batched scenario's `rvs` against each slice alone).
  - **Cost:** the members run one after another, so a batch of B costs B times one member, with nothing gained from vectorizing across members. Measured on the reference laptop (empirical beta, d = 3, 2,000 draws): 0.077 s alone and 0.308 s for B = 4.
  - **Derivatives:** `custom_vmap` has no reverse mode, so a `jax.custom_jvp` rule differentiates the bare sampler, without the batching rule. A batch taken inside a derivative is therefore a plain `jax.vmap`, equal to its members alone within rounding only. Measured (same model, B = 4, `jax.jvp` through a marginal's coefficients): every sample within 6 ulps of its column's largest magnitude. A single call inside a derivative differs from the plain call by the same order, since the derivative compiles its own program. `test_sampling` checks that forward and reverse mode still give the samples' derivatives.
  - **Alternatives considered:** a plain `jax.vmap`, which XLA compiles per batch shape and which failed the bit-equality test as measured above; and a tolerance in place of bit equality, which FR-016 doesn't allow.
- **Decision, for column order:** nothing that produces an empirical beta joint sample sums over variables (R6, R14).
- **Risk:** XLA doesn't document that a row's result is independent of the other rows in its batch. The bit-equality tests are the evidence, and they run in CI on every Python version in the matrix. If one fails on a platform, the fix is in the kernel (for example a `lax.map` over single rows for that reduction), not a looser promise. Sampling under `jax.vmap` is the case where this happened, and `_each_member_alone` is that `lax.map`.
