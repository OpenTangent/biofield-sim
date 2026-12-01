# Live LLM-in-the-Loop Evaluation Suite (`eval_live/`)

This directory archives the reproducible protocols, benchmark runners, arm-blinded scorers, split manifests, and aggregate result JSON exports for the live Open Amity evaluations reported in §§6.6–6.9 of *Morphological Memory: Evaluating Basal-Cognition Priors, Convergent Graph Diffusion, and Epistemic Turn-0 Priming in Long-Horizon Synthetic Agents* (`v1.0.0`).

All LLM-free dynamical simulation scripts (`benchmark_v050.py`, `benchmark_reservoir_grid_v100.py`, `benchmark_wipe_v060.py`, `benchmark_setpoint_v070.py`, `convergent_setpoint_v100.py`, `benchmark_setpoint_v100.py`) and their JSON exports in the repository root remain preserved for Tables 1–3 provenance.

## Live Trial & Third-Party Judging Breakdown (`974` Total Live Trials)

- **`938` blind third-party `openai/gpt-4o-2024-08-06` trials (`temperature = 0.0`, zero manual overrides):**
  - **`558` strictly disjoint `LongMemEval` trials (§§6.7–6.8)** ($n = 186$ unique sealed items $\times$ 3 arms: `Arm B0`, `Arm B1`, `Arm A` [bundled `v2.1` wake-up `Prospective Attractors` on `182/186` items + Turn-0 priming]).
  - **`90` overlapping `rep30` sensitivity trials (§6.8)** (`anthropic/claude-haiku-5.5` over a 30-item stratified subset of `heldout_60`; never pooled into `n = 186`).
  - **`90` matched-denominator ceiling trials (§6.8)** (`30` Full-Context on exact `rep30` + `60` Oracle on exact `heldout_60`, `google/gemini-4-hydrogen`).
  - **`120` initial 3-arm `Wipe-20` conflicting-goal wipe-resumption trials (§6.9.1)** ($n = 20$ strictly independent scripted scenarios $\times$ 3 arms [`Arm B1`, `Arm B2`, `Arm A`] $\times$ 2 vendors [`google/gemini-4-hydrogen`, `anthropic/claude-haiku-5.5`]), audited strictly arm- and vendor-blinded via `audit_wipe20_gpt4o_external.py` $\rightarrow$ `wipe20_gpt4o_external_audit.json`.
  - **`80` simultaneous Williams Latin-square 2×2 factorial `Wipe-20` ablation trials (§6.9.2)** ($n = 20$ independent scenarios $\times$ 4 arms [`arm_b1`, `arm_a_ppr`, `arm_a_prime`, `arm_a_both`] on `anthropic/claude-haiku-5.5`, sealed `[B1, B2]` setpoints, constant `search_associative_hint = False`, `20/20` cross-arm `sys_hash` parity, `80/80` KV-cache invariant, `0/80` stale adoptions), executed and audited arm-blinded via `run_wipe20_factorial_ablation.py` $\rightarrow$ `wipe20_factorial_haiku55_factorial_gpt4o_audit.json`.
- **`36` exploratory `pilot_12` dev trials (§6.6):** Graded arm-blinded by `google/gemini-3.5-flash-lite` (`temperature = 0.0`; raw JSON scores `3/12` No-Memory, `8/12` ON, `9/12` OFF reported alongside two explicitly documented transcript-audited adjustments `item_06` and `item_10`).
- **Grading Rubric Provenance:** `LongMemEval` `gpt-4o-2024-08-06` scoring uses our custom arm-blinded JSON grading rubric in `score_confirmatory_v21_heldout60.py` (including up to $3 \times 4{,}500$-char `gold_session_excerpts` on `_abs` items; `3,500`-char stored excerpts for `heldout_36`), which is distinct from Wu et al.'s verbatim `yes`/`no` prompt templates.

## Split Discipline & Anti-Leakage Policy (`LongMemEval-S`, 500 Items)

1. **Public Dataset:** `LongMemEval` (`longmemeval_s_cleaned.json`, 500 instances, MIT Licence; Wu et al., ICLR 2025).
2. **Stratified Partition (`pilot_v039/dataset_split_manifest.json`, `seed = 20261118`):**
   - `dev_pool_ids`: **101** items (used exclusively for the §6.6 12-item pilot, zero-cost `dev40` retrieval calibration, and the 4-item `diagnostic_v2_1` check).
   - `heldout_pool_ids`: **399** locked items, partitioned with strictly zero pairwise overlap (verified automatically by `tests/test_reservoir_grid_and_eval_hygiene.py`) into:
     - **§6.7 `v2.0` Confirmatory Slice (`heldout_v2/heldout_36_manifest.json`, `seed = 20261121`):** `36` stratified items (`108` trials, `google/gemini-4-hydrogen`).
     - **§6.8 `v2.1` Confirmatory Slice (`heldout_v2_1/heldout_60_manifest.json`, `seed = 20261128`):** `60` fresh unseen stratified items (`180` trials on `google/gemini-4-hydrogen`; plus non-pooled `rep30` sensitivity replication on `anthropic/claude-haiku-5.5`).
     - **§6.8 Wave 2 Disjoint Expansion (`heldout_v2_1_wave2/wave2_disjoint_manifest.json`, `seed = 20261129`):** `60` fresh unseen Gemini items (`180` trials) + `30` strictly disjoint Haiku items (`90` trials).
     - **Untouched Locked Reserve:** **`213` held-out items** (`399 - 186 = 213`) remain strictly unseen and locked for future validation.
3. **Excluded from Git:** Sealed gold answer keys (`*_sealed_key.json`), 20 MB+ scrubbed LongMemEval dumps (`*_scrubbed_inputs.json`), raw `.env` API secrets, and live agent production directories are intentionally excluded from version control to prevent benchmark leakage and protect credentials.

## Inventory

| File / Directory | Paper Section | Description |
| :--- | :---: | :--- |
| `dev_retrieval_ablation.py`, `dev40_retrieval_ablation.json` | §6.7 | Zero-cost offline calibration (`n = 40` dev items) fixing `WP1–WP4`. |
| `verify_v2_slice2.py` | §6.7 | Zero-cost Slice 2 unrelated-chatter Silence-Gate audit (`n = 30`). |
| `run_pilot12_blinded.py`, `score_pilot12_blinded.py`, `pilot_v039/` | §6.6 | Exploratory `v0.3.9` pilot (`n = 12`, 36 trials, `gemini-3.5-flash-lite` judge). |
| `2026-11-21_v2_confirmatory_protocol.md`, `run_confirmatory_v2_heldout.py`, `score_confirmatory_v2_heldout.py`, `heldout_v2/` | §6.7 | Predeclared `v2.0` held-out ablation (`n = 36`, 108 trials; `gpt-4o` rescored). |
| `run_v21_diagnostic4.py`, `diagnostic_v2_1/` | §6.8 | In-sample 4-item diagnostic sanity check for `v2.1` framing (never pooled into confirmatory statistics). |
| `2026-11-28_v2_1_confirmatory_protocol.md`, `run_confirmatory_v21_heldout60.py`, `score_confirmatory_v21_heldout60.py`, `heldout_v2_1/` | §6.8 | Predeclared `v2.1` confirmatory held-out ablation (`n = 60`, 180 trials), `rescore_gpt4o_official.py` (`heldout_36`/`heldout_60`/`rep30`), and `run_fullcontext_oracle_v100.py` (`90` ceiling trials). |
| `run_replication_haiku55.py`, `score_replication_haiku55.py`, `replication_haiku55/` | §6.8 | Overlapping `rep30` cross-vendor sensitivity slice (`anthropic/claude-haiku-5.5`, `n = 30`, 90 trials). |
| `heldout_v2_1_wave2/` | §6.8 | Wave 2 zero-pseudoreplication expansion (`60` fresh Gemini + `30` disjoint Haiku = `90` items, `270` trials, `gpt-4o-2024-08-06`). |
| `compute_v100_master_stats.py`, `v100_master_stats.json` | §6.8 | Master zero-pseudoreplication aggregator (`n = 186`, exact McNemar + Wilcoxon + Holm, matched ceilings, native `LongMemEval-S` reweighting). |
| `live_wipe_v2_20/` | §6.9 | Upgraded `Wipe-20` conflicting-goal benchmark: 3-arm study (`run_live_wipe_v2_20scenarios.py`, `audit_wipe20_gpt4o_external.py` [`--recompute-stats-only`], `wipe20_gpt4o_external_audit.json`) and 80-trial Williams Latin-square 2×2 factorial ablation (`run_wipe20_factorial_ablation.py` [`--recompute-stats-only`], `wipe20_factorial_haiku55_factorial_gpt4o_audit.json`). |
| `live_wipe_resumption/` | §6.9 (archived) | Retired initial 6-scenario sequential-wipe pilot (superseded by `live_wipe_v2_20/`). |

## Requirements to Reproduce

- **Offline statistical re-verification (`$0.00`, no API keys):**
  - `python3 eval_live/live_wipe_v2_20/audit_wipe20_gpt4o_external.py --recompute-stats-only`
  - `python3 eval_live/live_wipe_v2_20/run_wipe20_factorial_ablation.py --recompute-stats-only`
  - `python3 -m pytest -v`
- **Live re-execution & full trace re-aggregation:**
  - Open Amity `v0.3.9` + `v2.1` runtime snapshot (`OPENAMITY_SNAP_SRC`, SHA-256 hashes recorded in each manifest).
  - Evaluation data directory (`BIOFIELD_EVAL_ROOT`, containing local `datasets/longmemeval_s_cleaned.json` and sealed keys/traces).
  - `OPENROUTER_API_KEY` environment variable (or `--agent-dir` containing `.env`) for live agent trials and blind `openai/gpt-4o-2024-08-06` (`temp = 0.0`) grading.
