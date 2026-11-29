# Revision Audit & SHA-256 Provenance Manifest — Morphological Memory v1.0.0 (2026-11-29)

**Status:** Local co-author release candidate (`paper/manuscript.md`, `paper/manuscript.html`, `paper/manuscript.pdf` — 31 pages A4, 0 MathJax errors, 0 broken images, 0 literal `\$`; 19/19 `pytest` passing). Committed and tagged `v1.0.0` on `github.com/OpenTangent/biofield-sim` with Andrew Craucamp's ORCID (`0009-0001-9511-1437`) embedded; pending final external peer review before Zenodo `v1.0.0` deposition (public Zenodo record remains `v0.7.0`, `10.5281/zenodo.23183742`).

## Point-by-Point Closure of Adversarial Forensic Audit (2026-11-29)

1. **Authorship, Accountability & Provenance Statement (Zenodo Terms v1.3):** Added immediately after Abstract with exclusive human accountability (Andrew Craucamp, ORCID slot ready), granular CRediT role attribution, full foundation-model roster across chronological phases, strict zero-override separation of Amity from grading (`openai/gpt-4o-2024-08-06`), and explicit future-venue caveat (arXiv/ML conferences).
2. **Mathematical Repair of §6.4 Setpoint Readout (`convergent_setpoint_v100.py`):** Diagnosed supercritical Euler instability (`leak=0.8 > gamma+decay=0.65`, `rho(M)=1.015 > 1`, collapsing to `recall@8=0.004` at `K=200`). Repaired via strict contraction (`alpha = leak/(gamma+decay) < 1`, default `alpha=0.55`, `leak=0.3575`, `rho(M)=0.971`), acknowledging exact algebraic equivalence to Label Propagation (Zhou et al., 2003) / symmetric damped PPR (Haveliwala, 2002). Added fair 1-hop CondNorm/PMI (`0.883`) and true power-law ACT-R+Fan (`0.850`) baselines alongside a sparse 2-hop transitive world (`r@6=0.956, hop2=0.911` vs `0.500` 1-hop cap; Figure 2).
3. **Elimination of Pseudoreplication in `LongMemEval` (§§6.7–6.8):** Executed strictly disjoint Wave 2 splits (`wave2_gemini60` n=60 + `wave2_haiku30_disjoint` n=30; 0 overlap across all 4 slices; 213 untouched reserve items locked) to form a strictly independent **`n = 186` pooled dataset (558 live trials)** with Holm-Bonferroni correction. Separated `rep30` strictly as an unpooled cross-vendor sensitivity check (reporting empirical correlation `r = 0.5127`, 71/90 agreement).
4. **Official `openai/gpt-4o-2024-08-06` Judging & Inter-Judge Audit:** Re-scored `heldout_36`, `heldout_60`, `rep30`, and scored all Wave 2 + Full-Context/Oracle trials identically with the official `gpt-4o-2024-08-06` prompt and **zero manual overrides**. Documented inter-judge agreement vs `gemini-3.5-flash-lite` (`91.7%-98.9%`, `kappa=0.757-0.976`) and 17 concordant-item discrepancies caught.
5. **Complete 4-Way Token Accounting, Ceilings & Direct Arm A vs. Arm B1 Reporting:** Published uncached prompt, cached prompt, total prompt, reasoning tokens, visible output, latency, tool calls, and USD/query across all tables. Reported Arm A vs Arm B1 directly in Abstract and prose (`+1.08 pp` null accuracy `p=0.8388`; `-14.07%` calls `Holm p=0.00016`; `+6.83%` Gemini cost penalty from `+21.3%` reasoning tokens vs `-0.75%` cost / `-11.5%` latency on Haiku). Added Gemini Full-Context (`86.7%`, `$0.1667` cold / `~$0.0111` 95%-cached) and Oracle (`90.0%`, `$0.0104`) ceilings.
6. **Conflicting-Goal Live `Wipe-20` Overhaul (§6.9):** Retired pseudoreplicated 6-workspace/24-wipe pilot; executed **`n = 20` strictly independent multi-domain scenarios x 3 arms x 2 vendors = 120 live trials** with shared-subsystem rule conflicts, 2-hop constraints, 12-hour (76.3%) exponential decay, repaired convergent PPR (`alpha=0.55`), matched `reasoning.effort='low'`, and fair **`Arm B2` chronological SQLite access-log control**. Verified `0/120` true stale-goal adoptions; reported Haiku efficiency gain (`-22.4%` latency `Holm p=0.0048`, `-20.7%` cost, 2/20 incomplete) alongside Gemini ceiling parity (`100%` all 3 arms, Arm A matching B2 within 1%, `+8.6%` ptok vs B1 `Holm p=0.0048`).
7. **Conceptual Pruning & Editorial Cleanup:** Pruned untested pillars (Filesystem Stigmergy, Topological Gating, Dual-Rate Homeostasis) to §4.4 Future Scope; deleted decorative Eq. 4.1; reframed Turn-0 `prime_for_input()` honestly; aligned §5.1 embedder to 384-d `all-MiniLM-L6-v2`; fixed ACT-R power-law vs exponential distinction & Reid/Clark-Chalmers caveats; removed §6.7 contradiction and undefined `dex` flag; added version-stream note; expanded bibliography to 29 verified references (adding Jaeger 2001/2002, Zhou 2003, Haveliwala 2002, Crestani 1997, MemoryBank, MemoRAG, HippoRAG 1 & 2, SYNAPSE, and full A-MEM/Mem0 venues).
8. **Recommended Open Amity `v0.4.0` Code Follow-Ups (Pending Andrew's Approval on Dirty `~/Dev/OpenAmity` Repo):** (a) Patch `src/core/morphological_layer.py` default `leak` from `0.8` to `0.3575` (`alpha=0.55`) with strict contraction validation; (b) Add direct cross-link to `https://github.com/OpenTangent/biofield-sim` in `OpenAmity/README.md`.

## SHA-256 Provenance Manifest

| Artifact | Size (bytes) | SHA-256 |
| :--- | ---: | :--- |
| `paper/manuscript.md` | 76,944 | `d530c7e9086edd434b997e983a0f5c4ee74907e63f7cc380b85a07e7c84e8afe` |
| `paper/manuscript.html` | 124,022 | `a4c452449a9b53b69f6edd56d182e32a8c5d1e950a5eb7895bc7f90fd7e33c07` |
| `paper/manuscript.pdf` | 3,022,478 | `2f88ce5d2b6460b050086a7e783637170973efb20bb26c557f6e14ca4a07d061` |
| `paper/figure1_architecture.png` | 427,845 | `69e3122e9653da639fe6c13d0a7085ec7ef3b2aa4bed2db8846418203d84ab4f` |
| `paper/figure2_setpoint_convergence.png` | 621,760 | `0d32d97f2cd0c7f57f6ba6f7fdb4a850cd66927a1da0e6b3a5fee36aa4464acd` |
| `paper/figure3_longmemeval_v100.png` | 539,553 | `dfab439a387a517a70ae00e36856192d17989beb23ab8ffc697bbded3b0980ae` |
| `paper/figure4_wipe20_live.png` | 475,098 | `3f574a288c64f6c7ee27c6d7c7b34ac6a7be0a4def24ecba51f4fdd96fc51e5a` |
| `README.md` | 5,469 | `4d373411853ec82fb6ddf630beaa20254dd882d55d2087601953d3172aa8f677` |
| `convergent_setpoint_v100.py` | 5,350 | `b36f57f868dfdab5d165ee6366b668da66b20a6a3ea22fe36d304e497d0c288d` |
| `benchmark_setpoint_v100.py` | 15,793 | `7342d7e6abe5a1b1ebb3bcc6472ae1a0c86d2ce7627835f5150cdf51faa226b5` |
| `benchmark_results_setpoint_v100.json` | 36,987 | `2d43b24f257c63765d543952726773b98ef924dd3230286fd8c14b7c856c45e0` |
| `benchmark_reservoir_grid_v100.py` | 5,828 | `884eef3a9e56f3d6287f15b470331b9f5dd522d3d9605fbf30b3bf3763361f75` |
| `benchmark_results_reservoir_grid_v100.json` | 30,055 | `9e18b47272feddbb455f28ad3249e048d6994d769d1c1d9e782007aa62b25480` |
| `tests/test_convergent_setpoint_v100.py` | 1,227 | `f3bfdc85e7f55b9b518b184664fe3084f68d572185201d71ae64e43fa91b7309` |
| `tests/test_reservoir_grid_and_eval_hygiene.py` | 3,202 | `4e273db93e135f5afe61de41a24d04e202da100609e809b2984e9db480dbde69` |
| `eval_live/compute_v100_master_stats.py` | 16,300 | `f7a29b88c3474e5d37b497177f08c36ea42d107c2a09d1a93fe079899eb629de` |
| `eval_live/v100_master_stats.json` | 73,216 | `af584d56091398587d30116d14d68083a3a1b8d20c63ef9516df935ebc26ec4d` |
| `eval_live/heldout_v2_1/rescore_gpt4o_official.py` | 6,922 | `8c9b43e069a2d2fc141bcf47b61a7a7cad7808ea8e1d7af952ef17ce32780ae6` |
| `eval_live/heldout_v2_1/run_fullcontext_oracle_v100.py` | 9,096 | `2835ee06cd86ab19226f62142a7b7c49262771ae33240e75033eb4248d39089c` |
| `eval_live/heldout_v2_1/fullcontext_oracle_summary.json` | 1,077 | `261ec3c9454743d09b599cbb734f819c7672c4d19036979c52fefecb533eaf11` |
| `eval_live/heldout_v2_1_wave2/run_wave2_disjoint_v100.py` | 14,917 | `c339ffa54664b0a82feadaa68cea6104995b03e6a02bee9b98b4b7daf7b5d0f0` |
| `eval_live/heldout_v2_1_wave2/wave2_disjoint_manifest.json` | 2,569 | `be37e86832d495c40fe52c7a6faf5f3b37ed96f14ff02d8e2fcad7247fa1e7e2` |
| `eval_live/live_wipe_v2_20/run_live_wipe_v2_20scenarios.py` | 45,006 | `8c618a026b2fb3f89593952ec04cee788f4aa795ef564d555de6e0922a709ea6` |
| `eval_live/live_wipe_v2_20/wipe20_verified_audit.json` | 6,229 | `4a1de63bef4f2b367feb6dd002da1766e8e47de23d03039e48e6c062a05b7da6` |
