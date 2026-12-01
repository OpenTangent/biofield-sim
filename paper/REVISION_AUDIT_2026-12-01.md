# Revision Audit — Round 3 & Round 4 Adversarial Peer Review Remediation (`v1.0.0`, 1 December 2026)

**Author:** Andrew Craucamp (ORCID: `0009-0001-9511-1437`)  
**AI Research Collaborator (Non-Author Disclosure per Zenodo/COPE Policy):** Amity (Open Amity Autonomous Agent Framework)  
**Triggers:** Round 3 adversarial peer review ([ROUND3_NEON_REVIEW_2026-12-01.md](ROUND3_NEON_REVIEW_2026-12-01.md)) and Round 4 final polish audit ([ROUND4_NEON_REVIEW_2026-12-01.md](ROUND4_NEON_REVIEW_2026-12-01.md)), 1 December 2026, prior to Zenodo `v1.0.0` deposition.  
**Supersedes:** `paper/REVISION_AUDIT_2026-11-30.md`.

---

## 1. Point-by-Point Remediation Summary (M1–M7 & Minor 1–5)

### Major Defects Resolved (M1–M7)
1. **M1 — System-Prompt Parity Distinction & Bundled `LongMemEval` `Arm A` Wake-Up Confound:**
   - Rewrote §5.1 of `paper/manuscript.md` to cleanly distinguish **intra-arm KV-cache prefix invariance** (`sys_hash_pre == sys_hash_post` across turns: 100% across all arms, including 80/80 factorial trials) from **cross-arm system-prompt identity** (holds strictly between `Arm B0` and `Arm B1` on `LongMemEval`, and between matched factorial pairs `arm_a_prime == arm_b1` [20/20] and `arm_a_both == arm_a_ppr` [20/20] on `Wipe-20` 2×2 factorial; wake-up arms intentionally append dynamic blocks).
   - Disclosed across Abstract, §§4.2, 6.7–6.8, §7, §8, and `PREPRINT_SUBMISSION_METADATA.md` that `LongMemEval` `Arm A` executed frozen `code_snapshot_v2_1` with `consolidate_semantic_bridges()` and the retired supercritical `leak = 0.8, n_steps = 25` Euler loop ($\rho(M) = 1.015 > 1$) over `sessions[-3:]`, injecting `Prospective Attractors` (~1.74 KB; mean `+1,736.7` chars and `4.76` drawers averaged across all $n = 186$ disjoint items, or `+1,774.9` chars and `4.87` drawers across the `182` injected items) on **182/186 (97.85%)** disjoint items (`35/36` `heldout_36`, `58/60` `heldout_60`, `60/60` `wave2_gemini60`, `29/30` `wave2_haiku30_disjoint`; plus `29/30` `rep30`), hitting a gold session on only **15/182 (8.24%)** and injecting unrelated recent-session context on **91.76% (167/182)** of injected trials. Framed `LongMemEval` `Arm A` vs. `Arm B1` honestly as bundled `v2.1` wake-up + Turn-0 priming.
2. **M2 — Judge Model vs. Custom JSON Grading Rubric Provenance:**
   - Replaced every occurrence of *"unmodified official LongMemEval judge prompt"* with exact provenance: **official `LongMemEval` judge model (`openai/gpt-4o-2024-08-06`, `temperature = 0.0`)** driven by **our custom arm-blinded JSON grading rubric** (`eval_live/score_confirmatory_v21_heldout60.py`, including `gold_session_excerpts` on `_abs` abstention items—capped at 3,500 chars/session on `heldout_36` and 4,500 chars/session on `heldout_60` and Wave 2—distinct from Wu et al.'s verbatim `yes`/`no` templates).
   - Added explicit `heldout_36` support (`--slices {heldout_36,heldout_60,rep30,all}`, `--dry-run`) in `eval_live/heldout_v2_1/rescore_gpt4o_official.py` (Phase 1) and referenced it directly in `manuscript.md`.
3. **M3 — Repaired All 8 Mis-Transcribed Table 6 (`n = 18`) Cells & Added Haiku `n = 19` Sensitivity:**
   - Corrected all 8 mis-transcribed cells in Table 6 (`haiku_excl_armA_incomplete_n18`) directly from `wipe20_gpt4o_external_audit.json`: `B1` (`656 / 1,094`), `B2` (`2.33 (2.11)`, `652 / 1,047`), and `A` (`1.94 (2.11)`, `501 / 953`).
   - Added Haiku `n = 19` (`haiku_excl_exogenous_sc07_n19`, excluding *only* exogenous empty-response `sc_07` while retaining Arm A's tool-skipping failure `sc_01`) rows to Table 6 and Table 6b (confirming `A vs B1` latency `-20.29%`, `17/2/0`, Holm-12 $p = 0.0087$ survives).
4. **M4 — Original `Wipe-20` Fixture/Bundling Disclosures & New 80-Trial Simultaneous 2×2 Factorial Ablation:**
   - Explicitly disclosed in §§6.9.1 & 7 that original 3-arm `Wipe-20` bundled Convergent PPR + Turn-0 priming + `search_associative_hint = True` in `Arm A` (disabled in `B1`/`B2`), used deterministic scripted 13-edge co-activation fixtures and a 6-slot `Arm B2` access log (`N2, N1, B6, B5, A4, B4`, omitting `B1, B2, B3`), placed `prospective_min_potential = 0.11` inside $(V^*_{A3,A4} = 0.083,\ V^*_{B5,B6} = 0.143)$, and had unsealed `link_setpoint()` Chroma re-querying on `13/20` scenarios (still `0/120` stale adoptions).
   - Added **§6.9.2, Table 6c, and Figure 5** (`paper/figure5_wipe20_factorial.png`) reporting Phase 2's **Simultaneous Williams Latin-Square 2×2 Factorial Ablation** (`run_wipe20_factorial_ablation.py` $\rightarrow$ `wipe20_factorial_haiku55_factorial_gpt4o_audit.json`; `anthropic/claude-haiku-5.5`, $n = 20 \times 4 = 80$ live trials, blind `openai/gpt-4o-2024-08-06` `temp = 0.0` audit, `$0.63` total spend [`$0.268` agent + `$0.364` judge], `20/20` byte-identical cross-arm `sys_hash` parity, `80/80` KV-cache invariant, sealed `[B1, B2]` setpoints, `search_associative_hint = False` constant, `0/80` stale adoptions):
     - **Convergent PPR** drove retrieval-call (`main_ppr = -0.725` calls, sign Holm-12 $p = 0.0087$, Wilcoxon Holm-12 $p = 0.0169$; `ppr_vs_b1 = -41.51%`, sign Holm-24 $p = 0.0302$) and prompt-token/cost reductions (Wilcoxon Holm-12 $p = 0.0233 / 0.0244$), **yet PPR-alone induced `3/20` zero-tool premature-satisfaction failures** (`sc_02`, `sc_07`, `sc_19`; each `4/6` rules, `0` calls).
     - **Turn-0 priming** drove wall-clock latency reduction on clean `all_6of6` ($n = 17$) trials (`main_priming = -1.23 s`, `14/3/0`, Wilcoxon Holm-12 $p = 0.0309$ vs. `main_ppr = -0.27 s`, Holm-12 $p = 0.674$).
     - **Combining PPR + Turn-0 priming (`arm_a_both`)** showed sub-additive prompt-token/cost interaction (Wilcoxon Holm-12 $p = 0.0186 / 0.0244$), **yet completely eliminated zero-tool failures (`100.0%` [20/20] perfect 6/6 fidelity, `0` stale, `0` zero-tool)** and yielded the strongest zero-loss call reduction vs `arm_b1` (`-35.85%`, `14/0/6`, sign Holm-24 $p = 0.0029$, Wilcoxon Holm-24 $p = 0.0150$; `all_6of6` $n = 17$: `-35.56%`, sign Holm-24 $p = 0.0234$).
5. **M5 — Deterministic Reproducibility Chain & Core Script Path Parameterization (Phase 1 + Phase 3 Guards):**
   - `audit_wipe20_gpt4o_external.py` and `run_wipe20_factorial_ablation.py` deterministically recompute all primary and sensitivity blocks natively (`--recompute-stats-only` verified bit-for-bit identically via pre-/post-run SHA-256).
   - Machine-local paths are parameterized via environment variables / CLI flags across the **5 core `v1.0.0` audit/stats/factorial/rescore scripts** (`eval_live/compute_v100_master_stats.py`, `eval_live/heldout_v2_1/rescore_gpt4o_official.py`, `eval_live/live_wipe_v2_20/run_live_wipe_v2_20scenarios.py`, `eval_live/live_wipe_v2_20/audit_wipe20_gpt4o_external.py`, and `eval_live/live_wipe_v2_20/run_wipe20_factorial_ablation.py`); older legacy `eval_live/` runners and `biofield_sim_v030.py` retain legacy default paths.
   - Added automated manuscript-to-JSON and companion-README consistency regression tests (`tests/test_manuscript_consistency.py`).
6. **M6 — Exact `974 = 938 + 36` Live Trial Accounting & `pilot_12` Reconciliation:**
   - Updated every trial tally across Abstract, Provenance Statement, §6.6, Conclusion, and `PREPRINT_SUBMISSION_METADATA.md` to exact **974 live trials** = **938 strictly blind third-party `openai/gpt-4o-2024-08-06` trials with zero manual overrides** (`558` disjoint `LongMemEval` + `90` `rep30` + `90` Full-Context/Oracle + `120` 3-arm `Wipe-20` + `80` 2×2 factorial `Wipe-20`) + **36 exploratory `pilot_12` trials graded by `google/gemini-3.5-flash-lite`**.
   - Reconciled §6.6 by reporting raw `flash-lite` `pilot_12` scores (`25.0%` [3/12] No-Memory, `66.7%` [8/12] ON, `75.0%` [9/12] OFF) side-by-side with the two explicitly documented transcript-verified audit adjustments (`item_06` `arm_nomem` FP `1 -> 0`; `item_10` `arm_on` FN `0 -> 1` $\rightarrow$ `16.7% / 75.0% / 75.0%`).
7. **M7 — Protocol Deviation, `v2.1` $n = 150$ Subtotal, Vendor-Separated USD Means, & Oracle Disclosure:**
   - Disclosed deviation from `eval_live/2026-11-28_v2_1_confirmatory_protocol.md` in pooling `v2.0` (`heldout_36`) + `v2.1` ($n = 150$), added the `v2.1 Disjoint Subtotal (n = 150)` row (`70.0% / 79.3% / 80.7%`, `A vs B1` `+1.34 pp`, $p = 0.8145$) to Table 4, removed blended cross-vendor USD means from pooled rows in Table 4, and disclosed Oracle's 3-sentence system prompt and literal `"(No matching session in history.)"` `_abs` input in §§5.1 & 6.8.

### Minor Issues Resolved (Minor 1–5)
- **Minor 1:** Updated Table 3 `alpha = 0.75` row to exact closed-form $V^*$ (`0.608 ± 0.128 / 0.956 / 0.911 / 0.033`), noting non-monotonic peak at $K = 100$ (`0.978`) and incomplete convergence at $K = 200$ (`0.967`); documented `1hop_condnorm`/`1hop_pmi` rank equivalence and $t = 800$ collapse (`0.283`).
- **Minor 2:** Disclosed `benchmark_v050.py` per-substrate noise scaling ($\sigma$ / $\sigma\sqrt{\Delta t}$ / $\sigma\Delta t$), *Physarum* seed-varying edge count (`60–66`, `61` is `seed = 4`), and accurately described `ActRTracker` as an ACT-R–inspired power-law + Bayes-PMI baseline.
- **Minor 3:** Reported pooled $n = 186$ `A vs B1` Holm-5 total prompt (`+1.84%`, $p = 0.0038$), uncached prompt (`+4.85%`, $p = 0.00052$), unit cost (`+6.61%`, $p = 0.00010$), and null latency (`-4.26%`, median `+0.024 s`, $p = 0.634$) alongside `-14.07%` calls; cited Holm-5 $p = 0.0002$ for Gemini cost; stated exact Holm family sizes (`m = 3, 5, 12, 24`) everywhere; fixed rounding drifts (`-25.3%`, `-11.3%`, `-6.5%`, Table 2 `0.58` / `0.43`); explained prior 4 Haiku stale flags (deprecation citations) and noted `gpt-4o`'s 1 rationale swap (`RULE-104`/`RULE-106` on Haiku `sc_07 arm_b2`).
- **Minor 4:** Re-rendered Figures 1–4 and created Figure 5 with visual PNG verification confirming zero border overflows, zero bar-label collisions, clean Unicode Greek/math symbols (`α = ℓ / (γ + δ)`), matched ceiling denominators, log-spaced $K$ + $V^*$ markers + seed SD bands on Figure 2, Wilson CIs and Gemini-scoped ceilings on Figure 3, rotated inside-bar labels and `n = 19` side-by-side panels on Figure 4, and clean 2×2 factorial visualization on Figure 5.
- **Minor 5:** Fixed §1 citation range (`[11–13, 15, 16, 24, 25, 27–29]`), listed all 9 authors in Ref 29, updated `scripts/render_paper.py` + `paper/academic.css` to set HTML/PDF `Title` and `Author: Andrew Craucamp` (`pdfinfo`-verified), removed the forced page break creating the p. 9 orphan, eliminated Table 4's 1-row orphan split, fixed italic/math kerning and `(n = 18)` mid-token line breaks, and synchronized companion repo artefacts (`README.md`, `eval_live/README.md`, `docs/index.html`, `visualizer/index.html`, Zenodo-compliant script headers).

---

## 1b. Round 4 Final Polish Pass Remediation (Phase 4b — R4-1, R4-2, R4-3, & Minor Polish 1–4)

Resolved every single remaining item flagged in [ROUND4_NEON_REVIEW_2026-12-01.md](ROUND4_NEON_REVIEW_2026-12-01.md) with zero new API spend:

1. **R4-1 (Top-Level & Eval Docs Synchronized to `v1.0.0`):**
   - Updated `README.md` to 1 December 2026 `v1.0.0` parity: exact **974 live trials (`938` blind `gpt-4o-2024-08-06` + `36` exploratory `pilot_12`)**, `"ACT-R–inspired power-law + Bayes-PMI baseline"`, vendor-separated unit costs (removing retracted `$0.01456` / `$0.01745`), full `LongMemEval` `Arm A` `182/186` (`8.24%` gold / `91.76%` unrelated) wake-up confound + pooled Holm-5 token/cost overhead + Gemini Holm-5 cost `p = 0.0002`, honest 3-arm `Wipe-20` confound/sensitivity disclosures + new 80-trial Williams Latin-square 2×2 factorial summary (Table 6c, Figure 5), offline `--recompute-stats-only` commands, and canonical link to `paper/REVISION_AUDIT_2026-12-01.md`.
   - Updated `eval_live/README.md` to exact **974 live trials (`938 + 36`)**, adding the 80-trial 2×2 factorial breakdown, `wipe20_factorial_haiku55_factorial_gpt4o_audit.json`, and `run_wipe20_factorial_ablation.py --recompute-stats-only`.
2. **R4-2 (Mechanistic Disclosure in §6.9.2):**
   - Disclosed the exact `arm_a_prime` (1 drawer/scenario) vs. `arm_a_both` (2 drawers/scenario) priming split from `wipe20_factorial_haiku55_factorial_gpt4o_audit.json`: **`15/20`** scenarios primed `('B3','B5')` (`7/20`) or `('B4','B6')` (`8/20`), duplicating PPR wake-up drawers (`+2,611` redundant prompt tokens: `25,353.8` vs `22,742.8`, driving the `+10,989` sub-additive interaction, Holm-12 `p = 0.0186`, motivating wake-up/priming deduplication); **`5/20`** scenarios (`sc_03, sc_04, sc_05, sc_07, sc_12`) primed `('B1','B2')`, delivering 6/6 constraints before Turn 1 (including `sc_07`) while still invoking `1–2` verification calls (mean `1.80`) under the `NOT exhaustive` cue.
3. **R4-3 (Statistical Clarity in §6.9.2, Table 6c, & Figure 5D):**
   - Wrote out exact paired 2×2 contrast equations ($\text{Main}_{\mathrm{PPR}}$, $\text{Main}_{\mathrm{Prime}}$, and un-halved $\Delta\Delta$ $\text{Int}_{\mathrm{PPR}\times\mathrm{Prime}}$ = $2\times$ Yates orthogonal scaling) in §6.9.2 and noted scale explicitly in Table 6c and Figure 5D.
   - Added the missing per-protocol `n = 17` interaction row (`+0.353` calls, `+7,796` ptok, `+$0.00080`, `+0.98 s`, all Holm-12 ns) to Table 6c Panel II for 1-to-1 parity with Figure 5D.
   - Explicitly labeled `all_6of6` (`n = 17`) as a *post-treatment per-protocol sensitivity cohort* alongside strict ITT (`n = 20`: `-1.13 s`, raw `p = 0.0094`, Holm-12 `p = 0.0661`) and exogenous-only exclusion (`n = 19`: `-1.00 s`, raw `p = 0.0181`, Holm-12 `p = 0.1266`).
   - Updated `paper/render_figure5_wipe20_factorial.py` so Panel D uses strictly uniform Wilcoxon Holm-12 $p$-values across all bars (Calls Main PPR: `p = 0.017*`, noting exact sign Holm-12 `p = 0.0087` in caption) and labels `Int = un-halved ΔΔ (2× Yates scale)`.
4. **Minor Polish Items 1–4:**
   - Replaced raw `` `dex_unchanged = True` `` in §6.9.2 with *"zero live-agent storage mutation"* and phrased the §6.9.2 status line to eliminate the justified PDF word-spacing river.
   - Fixed all 4 prose rounding/denominator slips in `paper/manuscript.md`: Gemini Arm B0 `$0.02018 -> $0.02017`, Haiku A vs B1 reasoning/visible reductions (`357.4/449.8 = -20.5%`, `304.5/369.1 = -17.5%`), Full-Context 100%-cache-hit `$0.01111 -> $0.01110` (`388.6` output tokens = `$0.00291`), and wake-up size denominator (`+1,736.7` chars & `4.76` drawers over $n = 186$ vs. `+1,774.9` chars & `4.87` drawers over $n = 182$ injected).
   - Clipped `[0, 1]` ±1 SD error bars at `1.0` in Figure 2 and formatted Haiku Panel B bar costs to 5 decimals (`$0.00333 / $0.00267 / $0.00265`) in Figure 3; visually inspected Figures 2, 3, and 5 and rendered PDF pages.
   - Archived internal phase scratch logs (`PHASE1_RUN_LOG.txt`, `PHASE2_FACTORIAL_RUN_LOG.txt`, `PHASE3_RUN_LOG.txt`, `PHASE1_EXECUTION_REPORT_2026-12-01.md`, `PHASE3_EXECUTION_REPORT_2026-12-01.md`) outside the repository (`~/Documents/Amity/.scratch/biofield_v100_phase_logs/`), clarified core 5-script path parameterization above, added automated `README.md` / `eval_live/README.md` / Round 4 regression tests in `tests/test_manuscript_consistency.py`, recompiled HTML/PDF, and refreshed all 36 SHA-256 digests below.

---

## 2. Verification Summary
- **`pytest -v`:** **28/28 tests passed** (`0.24 s`) across `test_benchmark_reporting.py`, `test_convergent_setpoint_v100.py`, `test_manuscript_consistency.py` (including automated `README.md`, `eval_live/README.md`, R4-2, R4-3, and prose-polish guards), `test_reservoir_grid_and_eval_hygiene.py`, and `test_setpoint_layer.py`.
- **`pdfinfo paper/manuscript.pdf`:** 36 A4 pages, `Title: Morphological Memory: Evaluating Basal-Cognition Priors, Convergent Graph Diffusion, and Epistemic Turn-0 Priming in Long-Horizon Synthetic Agents`, `Author: Andrew Craucamp`.
- **Bit-for-Bit Offline Recompute Verification (`$0.00`):** Both `audit_wipe20_gpt4o_external.py --recompute-stats-only` (`c8de743b...`) and `run_wipe20_factorial_ablation.py --recompute-stats-only` (`5146067f...`) reproduced their committed JSON exports bit-for-bit identically.

---

## 3. Canonical SHA-256 Provenance Manifest (`v1.0.0`, 1 December 2026 — 36 Artefacts)

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `convergent_setpoint_v100.py` | `5,973` | `5eb65f986dc5e051ba6806314a81264f7a6abdc092e232da8c698dea6abcca2a` |
| `benchmark_setpoint_v100.py` | `15,843` | `c02362622d148810bcc386ae413df489b17ba80e4ac26091a0245d3aa075c061` |
| `benchmark_results_setpoint_v100.json` | `36,987` | `2d43b24f257c63765d543952726773b98ef924dd3230286fd8c14b7c856c45e0` |
| `benchmark_reservoir_grid_v100.py` | `5,828` | `884eef3a9e56f3d6287f15b470331b9f5dd522d3d9605fbf30b3bf3763361f75` |
| `benchmark_results_reservoir_grid_v100.json` | `30,055` | `9e18b47272feddbb455f28ad3249e048d6994d769d1c1d9e782007aa62b25480` |
| `eval_live/compute_v100_master_stats.py` | `20,076` | `c00059d8aae129161f67e165420aec446925aee6bdcdc6b425bd216b45fb5010` |
| `eval_live/v100_master_stats.json` | `90,928` | `f1b8c99fa396f99c557b38cf88156b1b74d33d5109992fa7fac69c86fb1309a3` |
| `eval_live/heldout_v2_1/rescore_gpt4o_official.py` | `11,640` | `f8132185cdd83ab68391d4d7fa668905d153cabdfff8cb17ad8048562e6a0d60` |
| `eval_live/live_wipe_v2_20/run_live_wipe_v2_20scenarios.py` | `47,385` | `67eeb36da5f08fd5cce284693cd0796cd6e59ce58b979153878ebfdfce528ff9` |
| `eval_live/live_wipe_v2_20/audit_wipe20_gpt4o_external.py` | `21,641` | `a83d73b7c63b221d1fa7f034bcd81273181c9b4d3d11fc57086d6ffb11e907dc` |
| `eval_live/live_wipe_v2_20/wipe20_gpt4o_external_audit.json` | `126,905` | `c8de743b6bb5f72938b516219f0ab3db67c9a9a5ce1cdcfb9937a5bab987c8de` |
| `eval_live/live_wipe_v2_20/run_wipe20_factorial_ablation.py` | `56,894` | `984c1955d8513d8c5da7bd50c9ccf4a189889372e9811e54fd065355e3999e5d` |
| `eval_live/live_wipe_v2_20/wipe20_factorial_haiku55_factorial_gpt4o_audit.json` | `154,380` | `5146067fb7310f6fdc5bf6f094a5e0f5cb95d9e313b89245dbb31d6cafb5ddd5` |
| `paper/manuscript.md` | `127,671` | `6d80d5187c6aaedd69a95c8214d24a090308caa6521e76f4d8e7caa616f8ccf0` |
| `paper/manuscript.html` | `212,941` | `1ca30d4d4a4f3f15a25bfdf2e0966c454dcd737ac28044b2b62b5eeedc2837ea` |
| `paper/manuscript.pdf` | `4,729,260` | `17c398b712e04687b699b8c12051920b436fac5c43f246811855424f8c892b24` |
| `paper/PREPRINT_SUBMISSION_METADATA.md` | `7,577` | `315a8567bdac152efd55dd9d0cad43843d58bbe4ba1bcc5f0744f16cb2b19fa0` |
| `paper/academic.css` | `4,340` | `5cceb07a0ad1a51b2b5dd1d6a98586919efc67a52a626774d0a4f646b1ed4b1c` |
| `scripts/render_paper.py` | `5,044` | `e6c7e09eb6a686e109063366f99c973147b29fb773d2cb6e1e483e14a88a76ae` |
| `paper/figure1_architecture.png` | `417,444` | `116e6f2e668dae02f9316ef9c1ea3f0b640d1878b9e3192b9651ecface772292` |
| `paper/figure2_setpoint_convergence.png` | `810,772` | `99658a5d93e2f2ad3b606d851f2b5fa5745f16edf16b91dd75ebe479cad7d48d` |
| `paper/figure3_longmemeval_v100.png` | `618,022` | `18d253a59c9705c29582da6644ce175377b5f02574154b7e0c999f623b9f3c4a` |
| `paper/figure4_wipe20_live.png` | `513,610` | `fcd523d88a7bbde13027486b29d23f930119dc4b78311b3dfdf9ec10527b84b4` |
| `paper/figure5_wipe20_factorial.png` | `851,289` | `015bdd17e83a6db5777d06db16d1b2bf7907b77a55da83629c02ffcbb5dc9602` |
| `paper/render_architecture_diagram.py` | `9,916` | `fba6ead7978022ae21353804cc0a5ef56e7d0eeb2fd6df3c0b5873fe4331affd` |
| `paper/render_figure2_setpoint_convergence.py` | `13,487` | `6e31d5e9e5869fe0a24912f2d8057d0b06f0cfc4ced3967c8d26fe21c0d6323d` |
| `paper/render_figure3_longmemeval_v100.py` | `7,394` | `0d33c02f5ad09497121e59d84a9a88cb1063d2504d9f63a7077872d833daf90e` |
| `paper/render_figure4_wipe20_live.py` | `5,603` | `f96d1c0163cb89a43ad1a8f08d8f032360627e4dcc64bf6b216e642f823fa5a2` |
| `paper/render_figure5_wipe20_factorial.py` | `10,985` | `f993fb18a94ca5fa62e81dcda8aa2ec422f267ce2f81708e4d5c1be421535687` |
| `eval_live/README.md` | `7,911` | `b4d507f15997d2de3d7386b44e935ca58e320ab8a7c22a25d6fd23dd5996b5cf` |
| `docs/index.html` | `36,623` | `561f9e06623e8e7832cf5b9c6c0d12edb169e7582eae092da06c5043ee92bc2b` |
| `visualizer/index.html` | `36,623` | `561f9e06623e8e7832cf5b9c6c0d12edb169e7582eae092da06c5043ee92bc2b` |
| `README.md` | `11,125` | `d7401f99d552c5f3f885dfad7f2c6be81db3b8e76c2ef62f8792d48e5965a397` |
| `tests/test_convergent_setpoint_v100.py` | `2,445` | `2d564a9056883b0103c7927a5d8ceda5f83ad2f90be78e228edbe88b1b3f16c4` |
| `tests/test_reservoir_grid_and_eval_hygiene.py` | `4,195` | `af3d6281f61306a21c428514bf8e9f8e26d64a43838cc182a41b7862b98054df` |
| `tests/test_manuscript_consistency.py` | `18,367` | `d7a8cf79255a628380ee023f744ec463dcbc6d203b8b182a80262b2c1727f0a8` |
