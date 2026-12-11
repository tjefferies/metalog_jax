# Checklist Review: Copulas with Metalog Marginals

**Feature**: `001-metalog-copula`

**Date**: 2026-12-10

**Checklists reviewed**: `checklists/reproducibility-conditioning.md`. This run reviewed the 2 items that were still unchecked (CHK010 and CHK014). The 41 items already ticked were skipped (no `--recheck`). `checklists/requirements.md` was skipped, because `/speckit-specify` and `/speckit-clarify` own it.

**Mode**: applied. Verdicts and notes are recorded in the checklist file, replacing the earlier notes on the 2 items.

**Independence**: independent review. The reviewer wrote neither the spec nor the checklist in this session, and judged both items from the files: spec.md, plan.md, tasks.md, research.md, data-model.md, quickstart.md, both contracts and the constitution. No source code or tests were opened.

## Summary

| Checklist | Reviewed | Pass | Partial | Gap | Ambiguous | Conflict | N/A | Malformed | Still unchecked |
|---|---|---|---|---|---|---|---|---|---|
| reproducibility-conditioning.md | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The checklist now has 43 of 43 items ticked.

- **CHK010**: PASS. spec.md US5 scenario 5 and FR-018 now say what reordering alone does for each family: the uniform streams are unchanged for both, empirical beta samples are identical with the columns reordered, and Student-t samples may change.
- **CHK014**: PASS. contracts/json-format.md § Loading rules now lists the load-time ID check, and data-model.md § MetalogCopula lists the ID rules in its invariants. Both match spec.md FR-018 and FR-026.

## Open items

None.

## Observations outside the item verdicts

These didn't change either verdict. They're places where the artifacts are not yet in step with each other.

- **tasks.md is older than the spec.** It was last changed on 2026-12-09, before the 2026-12-10 changes to spec.md, plan.md, research.md, data-model.md and the contracts. Two requirements added since have no task:
  - **Load-time ID check (FR-018, FR-026):** T031 lists the `ValueError` cases for loading (unknown format, version, keys) but not a file with duplicate or negative IDs, or a row stream ID equal to a variable ID. T034 doesn't mention the check either.
  - **Reordering (FR-018, US5 scenario 5):** T010 tests that permuting variables permutes their streams. No task tests that empirical beta samples are identical under reordering, which plan.md § Constitution Check (Principle VI) and research.md R19 list as planned.
- **Conditional samples under reordering.** research.md R14 and contracts/python-api.md § Sampling streams say that for a conditioned scenario only the streams are guaranteed under reordering, not bit-for-bit samples. spec.md FR-018 states the empirical beta sample guarantee without saying it's limited to the joint model's sampling.
- **Negative row stream ID.** contracts/python-api.md, contracts/json-format.md and data-model.md reject a negative `row_stream_id`. spec.md FR-018 rejects "IDs that are negative", which can be read as variable IDs only.

## Next steps

- **Gaps, ambiguities, conflicts and partials:** none left.
- **N/A and malformed items:** none.
- **Gate:** every checklist is fully checked (`requirements.md` 16 of 16, `reproducibility-conditioning.md` 43 of 43), so `/speckit-implement` passes its checklist gate without stopping.
- **Before implementing:** consider regenerating or updating tasks.md, so the load-time ID check and the reordering test have tasks.
