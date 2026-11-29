# v1.0.0 (Local Release Candidate) manuscript & repository audit — 28 November 2026

**Status:** local co-author release candidate (`paper/manuscript.md`, `paper/manuscript.html`, `paper/manuscript.pdf`, `README.md`, `eval_live/`, `benchmark_reservoir_grid_v100.py`). Nothing committed, pushed to GitHub, or deposited to Zenodo pending project-owner review; public Zenodo record remains `v0.7.0` (`10.5281/zenodo.23183742`).

## Summary of Scientific Additions (v0.9.0 -> v1.0.0)

1. **Settled §6.2 Predeclared Reservoir Hyperparameter Grid (`benchmark_reservoir_grid_v100.py`, $0.00):** Executed 81 configurations (27 FHN, 27 Physarum, 27 matched N=64 ESN) on disjoint validation (`[100,101,102]`) and test (`[0..4]`) splits. Matched ESN (`MC(0)=9.74`, `NARMA-10=0.485`) outperformed tuned FHN (`2.74`, `0.772`) and Physarum (`0.02`, `0.780`), formally retiring continuous reservoir computing per §6.2.
2. **Added §6.8 Confirmatory `v2.1` Held-Out Ablation (`n = 60`, 180 trials on `google/gemini-4-hydrogen`, $3.2360 all-in) & Cross-Vendor Replication (`n = 30`, 90 trials on `anthropic/claude-haiku-5.5`, $0.2407 + judge):**
   - Zero overlap with `dev_pool_ids` (`101`) or `heldout_36` (`36`), leaving **303 untouched held-out items locked in reserve**; `dex_authoritative_state_unchanged = true`; 100% KV-cache invariance; 0 judge discrepancies on verbatim audit of all 16 ($n=60$) and 14 ($n=30$) disagreement/abstention items.
   - On `gemini-4-hydrogen`, `Arm A (v2.1)` became the #1 arm at **52/60 (86.7%)** (including **10/10 on `knowledge-update`** and **3/3 = 100% zero-tool accuracy**) vs `Arm B1` 50/60 (83.3%) and `Arm B0` 46/60 (76.7%; `A` vs `B0` +7/-1, `p = 0.0703`, `-31.2%` tools, `-17.6%` tokens, `-12.8%` USD, `-9.8%` latency).
   - Combined cross-vendor `B1` vs `B0` (`n = 126` sealed trials): **+18/-6, exact two-sided McNemar `p = 0.0227`**.
3. **Added §6.9 Live LLM-in-the-Loop §5.3 Wipe-Resumption & Goal-Switch Benchmark (48 trials, 2 vendors, $0.6980 total):**
   - Pooled across `gemini-4-hydrogen` (`n=12` wipes) and `claude-haiku-5.5` (`n=12` wipes): `Arm A (Morpho v2.1)` achieved **100.0% constraint fidelity on 24/24 wipes with 0 verified stale-goal intrusions** vs `Arm B1` 94.4% (`17/24` perfect, 1 verified stale intrusion; exact McNemar **`p = 0.0156`**), while cutting retrieval calls **`-38.5%`** (2.00 vs 3.25, exact sign **`p = 0.0001`**), tokens `-12.2%`, and latency `-15.9%`.
4. **Added Publication Figures & Reproducibility Kit (`eval_live/`):** Rendered & visually verified `figure2_wipe_resumption_live.png` and `figure3_longmemeval_v21_ablation.png` (300 DPI), compiled 36-page A4 `paper/manuscript.pdf` (0 MathJax errors, 0 literal escaped dollars), refreshed `README.md`, and verified 16/16 `pytest` checks including anti-leakage hygiene.

## Artifact Provenance (SHA-256)

### Frozen Open Amity `v2.1` Snapshot (`code_snapshot_v2_1/src`, sealed in `heldout_60_manifest.json`)
- `core/palace_fts.py`: `8966f1d1e8e91aa4e8ad638ffb26244cbf60cc6f3806252d2f5a18f703b16222`
- `core/mempalace_manager.py`: `b3053fbc59b97eb85b721ae64c8c3d4329a3728151595184f039669521603f12`
- `core/morphological_layer.py`: `bfef7e33be0797a7418f89490d3fb2698b0be84cbb52090d41e885fda26ed899`
- `core/orchestrator.py`: `7d28b9057436cd6627c13c2327b051fbb0611c12959effaa5d867bead1a68728`
- `core/openrouter_worker.py`: `de562e2228fe82a8591a590535236427eaf225a86c1c27a11125f40366530467`
- `config/settings.default.json`: `36405526a4bd6175e6171e26abecf71cfe19f776b42d695acfcf1f03e6126073`

### New v1.0.0 Benchmarks, Results, Figures & Manuscript (`biofield_sim`) 
- `benchmark_reservoir_grid_v100.py`: `884eef3a9e56f3d6287f15b470331b9f5dd522d3d9605fbf30b3bf3763361f75`
- `benchmark_results_reservoir_grid_v100.json`: `9e18b47272feddbb455f28ad3249e048d6994d769d1c1d9e782007aa62b25480`
- `eval_live/run_v21_diagnostic4.py`: `38ead6ad9788f152e1f4015744442c4fb4017272af9b71d168e5157eb379391a`
- `eval_live/diagnostic_v2_1/diagnostic_v2_1_results.json`: `9f317fda1a8f38619c2d47efbdb6bbd5e63d1fc1340b9589f9b950dd33486323`
- `eval_live/run_confirmatory_v21_heldout60.py`: `4f035e4bf65572a4eef51432d79a0174d17fcb34674727f72164e2f84b9123e3`
- `eval_live/score_confirmatory_v21_heldout60.py`: `8cfd647ff25318a4a14a5e6d803703352a2e6ff32f615c01a0f223899cc431dd`
- `eval_live/heldout_v2_1/heldout_60_manifest.json`: `81086ecdea427972d2686dadd8f173613cb9ffc0632cbb27362f7bc5d781772f`
- `eval_live/heldout_v2_1/heldout_60_run_summary.json`: `f327c434c22f2442159481fab8c7f10beb9fc851f1622d255ad75b6c6251a179`
- `eval_live/heldout_v2_1/heldout_60_scored_results.json`: `b1409f71f336162e1eb05b468138728c2e7a4c59ad57089ec17a081496db607e`
- `eval_live/run_replication_haiku55.py`: `aa3a48fe13e99076d9ab6490c885c6686e176d2ede6f5bc3d79384305865d836`
- `eval_live/score_replication_haiku55.py`: `1f402544634e6560d5a6c67d165b87efd4c7b49a3958089e587cf494a554e5f0`
- `eval_live/replication_haiku55/rep30_manifest.json`: `c01a0106ce3a3f5605f381a76f2ac90f67d450c35863e4c78bcf214fd4150808`
- `eval_live/replication_haiku55/rep30_run_summary.json`: `30134a3eb7981658494f7760b1e130ea5581b0e1d0c62e2f28bdf5db7255810c`
- `eval_live/replication_haiku55/rep30_scored_results.json`: `b38068df5645ebc60472b8d141970b0932d80be668304ef26bdce509985778b7`
- `eval_live/live_wipe_resumption/run_live_wipe_resumption_v100.py`: `1d26c1623169ecf5edb8d7a477c8a7b7bb89b44d23d24b1a3e4af0b2b135ad38`
- `eval_live/live_wipe_resumption/run_live_wipe_resumption_haiku55.py`: `ce9c3081795272d2d317902705965901f621f8907488935f7aef057f73aeda87`
- `eval_live/live_wipe_resumption/audit_live_wipe_resumption.py`: `2bfb6dc21786c2b8a79648cd350b1d38c9ead2924d857825c9444fc7ca93eefb`
- `eval_live/live_wipe_resumption/live_wipe_resumption_verified_audit.json`: `e5987671cf9f884ec1f36fbb5f6caec98ab521d295da5c18f5ef6f1c27b60ef5`
- `paper/figure2_wipe_resumption_live.png`: `6202c2759a3b844e9fc383f858965158812b68c836334306dbc0cb1638253043`
- `paper/figure3_longmemeval_v21_ablation.png`: `ed8bddd286fc56434dce11e75e5b77dc2587779e777d1fca4d74a1e0dfd1bf9b`
- `paper/manuscript.md`: `15c94dec7ebf66ea9cf6e4ccc40a1221fa70643261fce5a987225c964b4a8872`
- `paper/manuscript.pdf`: `cc2a8b291ccebb5c765b3ad799eeac3b7f2dd162c77af0d21826870ffd8fca67`
- `README.md`: `f02520e0a58a23eba0227f456d346c5e06fa28ab54bb8c8632dc916402bfca32`
