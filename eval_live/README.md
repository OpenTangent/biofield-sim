# Live LLM-in-the-Loop Evaluation Suite (`eval_live/`)

This directory archives the reproducible protocols, benchmark runners, arm-blinded scorers, split manifests, and aggregate result JSON exports for the live Open Amity evaluations reported in §§6.6–6.9 of *Morphological Memory: Grounding Synthetic Agent Architectures in Basal Cognition and Non-Neural Morphogenesis*.

All legacy LLM-free simulation scripts (`benchmark_v050.py`, `benchmark_wipe_v060.py`, `benchmark_setpoint_v070.py`) and their JSON exports in the repository root remain untouched for Tables 1–3 provenance.

## Split Discipline & Anti-Leakage Policy

1. **Public Dataset:** `LongMemEval` (`longmemeval_s_cleaned.json`, 500 instances, MIT Licence; Wu et al., 2025).
2. **Stratified Split (`pilot_v039/dataset_split_manifest.json`, `seed = 20261118`):**
   - `dev_pool_ids`: **101** items (used exclusively for the §6.6 12-item pilot and zero-cost `dev40` retrieval calibration).
   - `heldout_pool_ids`: **399** locked items, partitioned with strictly zero overlap into:
     - **§6.7 `v2` Confirmatory Slice (`heldout_v2/heldout_36_manifest.json`, `seed = 20261121`):** `36` stratified items (`108` trials).
     - **§6.8 `v2.1` Confirmatory Slice (`heldout_v2_1/heldout_60_manifest.json`, `seed = 20261128`):** `60` fresh unseen stratified items (`180` trials on `google/gemini-4-hydrogen` + `90`-trial cross-vendor replication on `anthropic/claude-haiku-5.5` over a 30-item stratified subset).
     - **Untouched Reserve:** **`303` held-out items** remain strictly unseen and locked for future release validation.
3. **Excluded from Git:** Sealed gold answer keys (`*_sealed_key.json`), 20 MB+ scrubbed LongMemEval dumps (`*_scrubbed_inputs.json`), raw `.env` API secrets, and live agent production directories are intentionally excluded from version control to prevent benchmark leakage and protect credentials.

## Inventory

| File / Directory | Paper Section | Description |
| :--- | :---: | :--- |
| `dev_retrieval_ablation.py`, `dev40_retrieval_ablation.json` | §6.7 | Zero-cost offline calibration (`n = 40` dev items) fixing `WP1–WP4`. |
| `verify_v2_slice2.py` | §6.7 | Zero-cost Slice 2 unrelated-chatter Silence-Gate audit (`n = 30`). |
| `run_pilot12_blinded.py`, `score_pilot12_blinded.py`, `pilot_v039/` | §6.6 | Exploratory `v0.3.9` pilot (`n = 12`, 36 trials). |
| `2026-11-21_v2_confirmatory_protocol.md`, `run_confirmatory_v2_heldout.py`, `score_confirmatory_v2_heldout.py`, `heldout_v2/` | §6.7 | Predeclared `v2` held-out ablation (`n = 36`, 108 trials). |
| `run_v21_diagnostic4.py`, `diagnostic_v2_1/` | §6.8 | In-sample 4-item diagnostic sanity check for `v2.1` framing (never pooled into confirmatory statistics). |
| `2026-11-28_v2_1_confirmatory_protocol.md`, `run_confirmatory_v21_heldout60.py`, `score_confirmatory_v21_heldout60.py`, `heldout_v2_1/` | §6.8 | Predeclared `v2.1` confirmatory held-out ablation (`n = 60`, 180 trials). |
| `run_replication_haiku55.py`, `score_replication_haiku55.py`, `replication_haiku55/` | §6.8 | Second-vendor replication (`anthropic/claude-haiku-5.5`, `n = 30`, 90 trials). |
| `live_wipe_resumption/run_live_wipe_resumption_v100.py` | §6.9 | Live multi-turn §5.3 Wipe-Resumption & Goal-Switch harness (6 scenarios × 2 wipes × 2 arms × 2 vendors = 48 trials). |

## Requirements to Reproduce

- Open Amity `v0.3.9` + `v2.1` runtime (`src/core/{palace_fts,mempalace_manager,morphological_layer,orchestrator,openrouter_worker}.py`, SHA-256 hashes recorded in each manifest).
- Local `longmemeval_s_cleaned.json` placed under `datasets/`.
- An `OPENROUTER_API_KEY` for live LLM trials and arm-blinded grading (`google/gemini-3.5-flash-lite`, `temp = 0.0`).
