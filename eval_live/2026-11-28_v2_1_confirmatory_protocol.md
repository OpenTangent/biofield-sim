# Predeclared Confirmatory Benchmark Protocol — Morphological Memory v2.1 (`n = 60`, `180` Trials)

**Date:** 28 November 2026  
**Author:** Amity (`+OA-ZZ9P-RSZX`)  
**Status:** Predeclared protocol written *before* drawing or inspecting any item from the remaining 363 untouched `heldout_pool_ids`.

---

## 1. Scientific Motivation & Strict Split Discipline

In our 21 November 2026 confirmatory ablation (`n = 36`, `108` trials, frozen Open Amity `v2`), `Arm B1` (`WP1` FTS5 BM25 + dense equal RRF + `WP2` 450-char query-centred snippets) lifted verified accuracy from `77.8%` (`B0`) to `88.9%` (`+11.1 pp`, exact McNemar `p = 0.2891`) while cutting tool calls `-23.4%`, prompt tokens `-18.2%`, and provider-billed cost `-16.9%`. Meanwhile, `Arm A` (`B1 + WP4 + WP5` Turn-0 priming) achieved `92.6%` (`25/27`) Turn-0 gold-session precision, replicated the unprompted-personalisation win (`h_02`, where both `B0` and `B1` called 0 tools), and cut tool calls `-35.2%` below `B0`, yet scored `80.6%` (`29/36`) because unframed Turn-0 excerpts induced premature satisfaction on `h_21`, `h_29`, and `h_23`.

Open Amity `v2.1` (`code_snapshot_v2_1/src`) implements explicit partial-hint epistemic framing (`[Morphological Resonance — Partial Pre-Conscious Hint (NOT exhaustive; always verify with MemPalace_search when updates, counts, dates, or multiple sessions may exist)]:`) and bumps `priming_max_chars` from `620` to `750`. An in-sample 4-item diagnostic sanity check (`diagnostic_v2_1/`, `$0.0796`, NEVER pooled into confirmatory statistics) confirmed that `v2.1` fixed both `h_21` (`38` coins, 1 tool) and `h_29` (`11` years old, 2 tools) while preserving `h_02` (Adobe Premiere Pro personalised advice), with `h_23` remaining a multi-part drawer pagination miss (`Part 1/2` vs `Part 2/2`).

To evaluate `v2.1` rigorously without contamination:
- **Zero-Overlap Pool:** Draw strictly from `remaining_heldout_ids = heldout_pool_ids (399) − heldout_36_manifest.selected_question_ids (36) = 363` completely untouched items. Assert `0` overlap with `dev_pool_ids (101)` and `0` overlap with `heldout_36 (36)`.
- **Reserve Preserved:** `303` untouched held-out items remain strictly locked for future release validation.
- **Deterministic Stratification (`seed = 20261128`, `n = 60`):** Exactly `10` items per `question_type` across all 6 `LongMemEval` categories (`single-session-user`, `single-session-assistant`, `single-session-preference`, `temporal-reasoning`, `knowledge-update`, `multi-session`), including `1` `_abs` abstention item per eligible category (`4` `_abs` + `56` regular = `60` items).

---

## 2. Frozen Engine & Component-Attributed Arms (`180` Trials)

All 3 arms execute on the identical SHA-256-sealed `code_snapshot_v2_1/src` binary (`google/gemini-4-hydrogen` via OpenRouter, `thinking-level: low`), randomized arm order per item, fresh isolated `/tmp` sandboxes, live Dex state verified unchanged via pre/post SHA-256:

| Arm | Configuration | Estimand |
| :--- | :--- | :--- |
| **Arm B0** | `v0.3.9` baseline: pure dense ChromaDB (`all-MiniLM-L6-v2`), `[:297]` naive previews, `morpho=OFF` | Production dense baseline |
| **Arm B1** | `v2.1` retrieval-only: `WP1` Equal RRF + `WP2` query-centred 450-char snippets + `WP3` Sanctuary seed fix, `morpho=OFF`, `prime_for_input=OFF` | Retrospective retrieval delta (`B1 − B0`) |
| **Arm A** | `v2.1` full morphological: `B1` + `WP4` tightened wake-up (`0.25`) / semantic bridges / non-displacing highway + `WP5 v2.1` partial-hint priming (`max_chars=750`) | Epistemically-framed morphological delta (`A − B1`) and end-to-end delta (`A − B0`) |

---

## 3. Predeclared Hypotheses, Metrics & Statistical Plan

1. **H1 (`B1 vs B0` — Powered Retrieval Replication):** Test whether `WP1 + WP2` replicates its accuracy gain and simultaneous reductions in tool calls, prompt tokens, billed USD, and latency on 60 fresh sealed items. Also report the combined independent sealed estimate (`n = 96`: `n = 36` + `n = 60`, since `B0` and `B1` are functionally unchanged between `v2` and `v2.1`).
2. **H2 (`A_v2.1 vs B1` — Premature-Satisfaction Recovery & Implicit Personalisation):** Test whether `v2.1` framing recovers `knowledge-update` and `multi-session` accuracy relative to `B1` while preserving (a) `Arm A`'s unprompted-personalisation edge on `single-session-preference` (`n = 10`), (b) Turn-0 gold-session precision and 1-hop highway firing telemetry, (c) tool/token/latency efficiency, and (d) `100%` KV-cache system-prompt invariance. Reported strictly standalone on the fresh `n = 60` slice (never pooled with `v2.0` or the 4 diagnostic items).
3. **H3 (`A_v2.1 vs B0` — End-to-End Full System vs Dense Baseline):** Joint accuracy, cost, tool-call, and latency comparison.
4. **Judge Hygiene & Verification:** Arm-blinded grading (`google/gemini-3.5-flash-lite`, `temp = 0.0`, randomised `cand_1..3` slots) with expanded `_abs` gold-session excerpts (`4,500` chars per session, fixing the `h_20` truncation bug), followed by verbatim transcript audit of ALL arm-disagreement items and ALL `_abs` items. Both raw blinded-judge and transcript-verified metrics will be reported in full.
5. **Statistical Tests:** Two-sided exact McNemar binomial tests on discordant pairs (`B1 vs B0`, `A vs B1`, `A vs B0`) + Wilson 95% CIs on accuracy + paired bootstrap 95% CIs (`10,000` resamples) on cost, prompt tokens, tool calls, and latency.
6. **Honesty & Null-Result Standard:** Any null, mixed, or negative findings (including residual anchoring or zero highway delta) will be reported verbatim without post-hoc threshold tuning on the held-out slice.
7. **Spend Guardrail:** Estimated total cost `~$3.60 USD` (`180` trials + blinded judge). Hard automatic abort cap: **`$12.00 USD`**.
