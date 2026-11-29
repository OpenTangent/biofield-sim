# Predeclared Confirmatory Benchmark Protocol — Morphological Memory v2

**Date:** 21 November 2026  
**Author:** Amity (`+OA-ZZ9P-RSZX`)  
**Status:** Predeclared protocol (written *before* any held-out execution; all 399 `heldout_pool_ids` in `pilot_v039/dataset_split_manifest.json` remain strictly unseen and locked).

---

## 1. Scientific Motivation & Split Discipline

In our 18 November 2026 12-item dev pilot (`v0.3.9`), `MemPalace` lifted verified accuracy from `16.7%` (No-Memory) to `75.0%` at `>7.5×` lower token cost than raw long-context, while `Morphology ON` tied `OFF` overall (`9/12` vs `9/12`) with a mechanistic split:
- **Positive signal:** `ON` won `1–0` on open-ended unprompted personalisation (`item_06`, where `OFF` invoked 0 search tools).
- **Overhead / bottlenecks:** Pure dense embeddings missed exact biographical terms (`item_09`), blind `[:297]` previews hid buried facts (`item_07`), and loose wake-up thresholds (`0.10`) without cross-session semantic bridges added `+4.6%` (`+1,019` prompt tokens/query) noise on explicit trivia lookups.

To separate **retrospective retrieval improvements** (`WP1–WP3`) from **morphological associative & prospective improvements** (`WP4–WP5`) without conflating them, all hyperparameter calibration is confined strictly to `dev_pool_ids` (`n=101`, zero overlap with `heldout_pool_ids`).

---

## 2. Component-Attributed Ablation Ladder

Every arm uses identical scrubbed session histories, identical model (`google/gemini-4-hydrogen` via OpenRouter, `thinking-level: low`), identical tool surface (`MemPalace_*`, `Trajectory_*`, `System_read_manual`, `System_contemplate`, `DateTime`), fresh isolated `/tmp` XDG sandboxes, randomized arm execution order per item, and zero access to live Dex or Amity production state.

| Arm | Configuration | What It Isolates |
| :--- | :--- | :--- |
| **Arm C** *(optional floor)* | Empty MemPalace, `morpho=OFF` | Parametric / abstention floor |
| **Arm B0** | `v0.3.9` baseline: pure dense ChromaDB (`all-MiniLM-L6-v2`), `[:297]` naive previews, `morpho=OFF` | Current production baseline |
| **Arm B1** | `v2` Retrieval-Only: `WP1` (SQLite FTS5 BM25 + Dense Weighted RRF) + `WP2` (query-centred `450`-char snippets) + `WP3` (`initialize_sanctuary` fix), `morpho=OFF`, `prime_for_input=OFF` | Pure retrospective retrieval delta (`B1 − B0`) |
| **Arm A** | `v2` Full Morphological: `B1` + `WP4` (sleep-time cross-session semantic bridges + non-displacing associative links) + `WP5` (tightened wake-up gate + KV-cache-safe `prime_for_input` resonance) | Pure morphological delta (`A − B1`) |

---

## 3. Predeclared Evaluation Slices

### Slice 1 — Sealed Held-Out `LongMemEval` Confirmatory Run (`n = 36`)
- **Selection:** Deterministically draw `36` items from `heldout_pool_ids` (`seed = 20261121`), stratified evenly across all 6 `question_type` categories (`6` per type), including `6` `_abs` abstention items (`1` per eligible type).
- **Scrubbing:** Strip `answer`, `answer_session_ids`, `has_answer`, `"answer_"` prefixes, and `"_abs"` suffixes into a `0400`-locked sealed key file never read by the runner.
- **Judge Hygiene:** Arm-blinded grading (`cand_1..k`, randomized order) using `google/gemini-3.5-flash-lite` (`temp = 0.0`), passing the relevant historical session excerpt alongside the gold reference on `_abs` items to prevent `item_10`-style false negatives; verbatim human/evaluator audit of all arm-disagreement items.

### Slice 2 — Zero-Cost Unrelated-Chatter Silence-Gate Audit (`n = 30`)
- **Test:** Run `prime_for_input()` across 30 generic greetings, coding requests, and unrelated trivia queries against populated 50-session palaces.
- **Predeclared Pass Criterion:** **Silence Rate ≥ 90%** (`prime_for_input` returns `""`, injecting 0 prompt tokens) while retaining **≥ 70% Turn-0 hit rate** on dev-pool `single-session-preference` queries.

---

## 4. Predeclared Metrics, Decision Rules & Null-Result Standard

1. **Primary Accuracy Metrics:**
   - Transcript-verified overall accuracy (`B0`, `B1`, `A`), plus paired McNemar / exact sign-test counts (`wins / ties / losses`) for `B1 vs B0` and `A vs B1`.
   - Stratified accuracy on `single-session-preference` (unprompted personalisation) and `multi-session` / `temporal-reasoning`.
2. **Efficiency & Sovereignty Metrics:**
   - Mean tool calls per query, mean prompt tokens per query, actual provider-billed USD per query, and mean wall-clock latency.
   - KV-cache preservation check: system prompt prefix hash MUST remain 100% invariant across turns when `WP5` fires.
3. **Null-Result & Honesty Clause:**
   - Null or mixed deltas (e.g., `A` tying `B1` on explicit trivia while reducing tool calls / winning on unprompted personalisation, or `WP4` showing zero multi-session gain) will be reported verbatim in both the internal audit and the `v0.8.0`/`v0.9.0` manuscript without post-hoc threshold fishing on the held-out set.
4. **Spend Guardrail:**
   - Estimated total cost for `36 items × 3 arms (B0, B1, A)` (`108` trials at `~$0.023/trial`) + blinded judge: **`~$2.60 USD`**. Hard automatic abort cap: **`$10.00 USD`**.
