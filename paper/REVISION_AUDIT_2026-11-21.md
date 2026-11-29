# v0.9.0 (Local Review Draft) manuscript update audit — 21 November 2026

**Status:** local co-author review draft (`manuscript.md`, `manuscript.html`, `manuscript.pdf`). Nothing committed, pushed to GitHub, or deposited to Zenodo; public Zenodo record remains `v0.7.0` (`10.5281/zenodo.23183742`) pending project-owner review. Further Morphological Memory LLM benchmarking (`v2.1` diagnostic and fresh `n = 60` sealed slice) is paused on project-owner directive until December 2026 to conserve API credits.

## Summary of Scientific Additions

1. **Added §6.7 (`Confirmatory Held-Out Component-Attributed Ablation (Morphological Memory v2, LongMemEval n = 36, 108 Trials) and v2.1 Framing Patch`), Table 5 and Table 6:**
   - Reports the zero-cost offline dev-pool retrieval calibration (`dev40`, `n = 40`, `$0.00`) that fixed `WP1–WP5` before any held-out execution (equal RRF `Any@5` `90.0% -> 97.5%`, `All@5` `77.5% -> 85.0%`; query-centred `450`-char snippets `60.0%–61.3% -> 77.4%` gold visibility; matched-budget `Top-5+2` vs `Top-7` tie motivating strictly non-displacing associative hints).
   - Reports the independent Slice 2 Silence-Gate audit (`verify_v2_slice2.py`, `n = 30`, `$0.00`): `28/30 (93.3%)` chatter silence against a live 51-session (`323`-drawer) frozen v2 palace with `_turn_touched = []` and Turn-0 hit on `item_06` (`sim = 0.58, kw`).
   - Reports all `108/108` predeclared confirmatory held-out trials (`36` stratified unseen items from the 399 locked `heldout_pool_ids`, `seed = 20261121`, `dev_overlap = 0`, `363` held-out items remaining untouched; total spend `$2.1636 USD` vs `$10.00` cap; `dex_authoritative_state_unchanged = true`; `100%` KV-cache system-prompt invariance).
2. **Dual Scoring Transparency & Paired Contrasts:**
   - Reports both raw arm-blinded LLM-judge scores (`google/gemini-3.5-flash-lite`, `temp = 0.0`: `28/36` `Arm B0`, `31/36` `Arm B1`, `29/36` `Arm A`) and verbatim transcript-verified scores (`28/36 = 77.8%` `B0`, `32/36 = 88.9%` `B1`, `29/36 = 80.6%` `A`), documenting the single confirmed blinded-judge false negative (`h_20 | arm_b1`, Session 030 UC Berkeley / NovaTech truncated in judge excerpt).
   - Reports exact paired contrasts and two-sided McNemar $p$-values (`B1 vs B0` verified `+6/-2`, `p = 0.2891`, alongside `-23.4%` tools, `-18.2%` prompt tokens, `-16.9%` billed cost; `A vs B1` verified `+1/-4`, `p = 0.3750`) and preserves full statistical humility regarding `n = 36` power.
3. **Mechanistic Discovery & Implemented `v2.1` Patch (Zero Unreported Benchmark Claims):**
   - Documents both `Arm A`'s replicated unprompted-personalisation win (`h_02` video editing / Premiere Pro where both `B0` and `B1` called `0` tools; `25/27 = 92.6%` Turn-0 gold-session precision) AND the exact diagnosed premature-satisfaction / priming-anchoring failure mode (`h_21`, `h_29`, `h_23`) under `v2.0`'s unframed Turn-0 wrapper.
   - Documents the implemented four-file `v2.1` epistemic-framing patch (`Partial Pre-Conscious Hint` header, `priming_max_chars` `620 -> 750`, legacy truncation fixture `350 -> 500`) explicitly as untested pending the December 2026 confirmatory cycle (`n = 60` from the remaining `363` untouched held-out items).
4. **Updated Abstract, §§3.5, 4.1, 4.2, 6, 6.2, 7, 8, and Code & Data Availability:** Aligns every cross-reference, limitation and availability note with `v0.9.0` while preserving all `v0.5–v0.8` negative and null findings intact.

## Artifact Provenance (SHA-256)

### Frozen Open Amity `v2` Snapshot (`code_snapshot_v2/src`, sealed in `heldout_36_manifest.json`)
- `core/palace_fts.py`: `8966f1d1e8e91aa4e8ad638ffb26244cbf60cc6f3806252d2f5a18f703b16222`
- `core/mempalace_manager.py`: `726d8c19406bfc7d092f882a9f24e5c59480ae82174b8b0c4af1f42e03acb74a`
- `core/morphological_layer.py`: `1e2be6ef2d19c46168cc14ee5a8beeaff1bcf4db952e47c1b29a6b47cae49b6d`
- `core/orchestrator.py`: `182a1f11a75c545834c2647181a3145e97c1d1068b27e6a131c78c94a86b1b05`
- `core/openrouter_worker.py`: `de562e2228fe82a8591a590535236427eaf225a86c1c27a11125f40366530467`
- `config/settings.default.json`: `563c18916370585698bd0b35cbc871265a9d4305a6174b0f0ab7190517723ee5`

### Evaluation Scripts, Calibration, Held-Out Results & `v2.1` Spec
- `dev_retrieval_ablation.py`: `8ce2b095e8aebaeb5ee312592d295320f73a2133e7d05979cb43ff26aa5ff55d`
- `dev40_retrieval_ablation.json`: `d090a9d8d220d77ad3d31b606c2bd3e9128f76329eb537e6842743b2bc52ba6d`
- `verify_v2_slice2.py`: `3bdbb410b93e3fb84a5251e3f4fc436a75b2d8271dff0fd5fc7d579a73e6ea7c`
- `run_confirmatory_v2_heldout.py`: `cd3128ab473d7b4cad55b18264f52733d2c7a2958e63f9c1afefa6d7fcb75edc`
- `score_confirmatory_v2_heldout.py`: `6aba66db0ae97ea24e527f0a94e0eee69643a930418930e1f01c8dc43d9e0918`
- `heldout_v2/heldout_36_manifest.json`: `eadb53cc501bde8a9aec73a3802063be14e9ae9333fe484c12fa3d6bf7b24ab5`
- `heldout_v2/heldout_36_run_summary.json`: `963c20ead539e0f91f1dc6d7f964c9b57d046f1f593939d04214b269db14b537`
- `heldout_v2/heldout_36_scored_results.json`: `840e411c7ab185c2e0bbb3387cc07d8f124a9e717c91fe035b7310392c892122`
- `2026-11-21_MORPHOLOGICAL_MEMORY_V2_1_PATCH_SPEC.md`: `5a5808265694d89caab39ca8450c46f0760e55cfc2b3e63db81255bd8a674173`
- `paper/manuscript.md` (`v0.9.0`): `34ebaf6c602aefd20fb2d28af3e747b906e7bcf9a76782b3706870280397a602`
