# Contract: saved-file format (`dumps` / `save`)

UTF-8 JSON with no non-standard tokens: ±∞ is written as `null`, and NaN is never written. Enums are stored by integer value. Marginals are embedded **as the existing metalog JSON objects**, which are exactly `json.loads(marginal.dumps())`, plus a type tag. Batched models and batched scenarios can't be serialized (`dumps` raises `ValueError`). The raw data is never stored.

## Joint model

```json
{
  "format": "metalog_jax.copula",
  "format_version": 1,
  "family": 0,
  "estimator": 0,
  "variable_ids": [101, 205, 330],
  "marginals": [
    {"type": "Metalog",    "model": {"a": [...], "metalog_params": {...}}},
    {"type": "SPTMetalog", "model": {"a": [...], "metalog_params": {...}}},
    {"type": "Metalog",    "model": {"a": [...], "metalog_params": {...}}}
  ],
  "parameters": { ... family-specific ... }
}
```

### `parameters` for `EMPIRICAL_BETA` (`family = 0`)

```json
{"num_rows": 2000, "ranks": [[1.0, 17.5, ...], ...], "row_stream_id": 331}
```

- **`ranks`:** n × d average ranks **without padding**, in the data's row order. Ranks alone don't reveal the data's values.
- **On load:** the padding, mask, `log_beta_norm` and `lattice_log_norm` are rebuilt from the current `_RankPadding` Enum, so changing it later never breaks a file (FR-028).

### `parameters` for `STUDENT_T` (`family = 1`)

```json
{"correlation": [[1.0, 0.42, ...], ...], "df": 4.0, "df_method": 1, "projected": false}
```

- **On load:** the Cholesky factor is recomputed, and positive definiteness is re-verified against the same eigenvalue floor as the fit (1e-10). The floor is documented behavior that can only go down, so a matrix that passed when it was saved passes in every later release (FR-028).

## Conditioned scenario

```json
{
  "format": "metalog_jax.copula.conditional",
  "format_version": 1,
  "parent": { ... joint model object above ... },
  "modes": [1, 2, 0],
  "lower": [14.0, null, null],
  "upper": [null, 2500000.0, null]
}
```

- **`null`:** a `null` in `lower` means −∞, and a `null` in `upper` means +∞. `FREE` entries are `null` in both.
- **`lower` and `upper`** are the bounds as the user gave them, not clipped to the support.
- **On load:** cached weights, conditional parameters and validation are recomputed, so outputs match the saved object exactly.

## Loading rules

- `MetalogCopula.loads` dispatches on `family`. `ConditionalMetalogCopula.loads` dispatches on `parent.family`.
- **Marginals** are rebuilt with `Metalog.loads` or `SPTMetalog.loads` according to `type`, then re-certified.
- **Variable IDs** are validated again, by the function `fit_copula` uses: `variable_ids` must be d distinct non-negative integers, and `row_stream_id` must be non-negative and equal none of them. A file that fails raises the same `ValueError` as the fit (FR-018, FR-026).
- **Ranks** (empirical beta) are validated by the model's constructor, which the fit also goes through: `ranks` must be `num_rows` rows of d finite values, each a multiple of ½ from 1 to n, with each column summing to n(n + 1)/2. A file that fails raises `ValueError` (FR-026).
- **Conditions** are validated again, by the function `condition` uses, with the same errors: an `EQUAL` value outside the support or on a bound, an empty interval or one outside the support, a mode that isn't a `ConditionMode` value, a Student-t `INTERVAL`, and empirical beta interval conditions with probability below 1e-300 (FR-025, FR-026).
- **Errors:** an unknown `format`, a `format_version` greater than the reader supports, or unknown or missing keys raise `ValueError`, following the existing `_check_serialized_keys` behavior.
- **Versioning:** a future `format_version` 2 must still read version-1 files (Principle VII).
- **Tuning constants:** no file stores one, so later tuning can't break a file. The 1e-300 rejection limit isn't a tuning constant. It's documented behavior: a scenario saved by this release must load in later ones, so the limit can't be raised without a breaking change (FR-028). The Student-t eigenvalue floor (1e-10) is the other one: load checks `correlation` against it, so it can't be raised without a breaking change either.
- **Identical outputs** after a reload means bit-for-bit on the same backend, platform and library versions (FR-007).
