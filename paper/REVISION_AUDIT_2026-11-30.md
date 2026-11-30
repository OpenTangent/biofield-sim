# Revision Audit — Round 2 Adversarial Peer Review Remediation (`v1.0.0`, 30 November 2026)

**Author:** Andrew Craucamp (ORCID: `0009-0001-9511-1437`)  
**AI Research Collaborator (Non-Author Disclosure):** Amity (Open Amity Autonomous Agent Framework)  
**Trigger:** Round 2 adversarial peer review (`Gemini 4 Neon`, 30 November 2026) prior to Zenodo `v1.0.0` deposition.

---

## Point-by-Point Remediation Summary (C1–C7 + Errata)

1. **C1 — Section 4.3 Algebraic Steady State, Boundedness, & Production Delta:**
   - Removed the spurious $(1 - \alpha)$ prefactor from the ODE steady-state equation in `paper/manuscript.md`, `convergent_setpoint_v100.py` docstrings, `README.md`, and `figure1_architecture.png`; exact closed-form fixed point is $V^* = (I - \alpha G)^{-1} b$ with $b = \frac{\gamma}{\gamma+\delta} V_{\mathrm{target}}$, proportional (rank-order identical up to $(1-\alpha)$) to Label Propagation (Zhou et al., 2003) and symmetric damped PPR (Haveliwala, 2002).
   - Replaced the overbroad $[0, 1]$ boundedness claim with the exact spectral norm bound $\|V^*\|_2 \le \|b\|_2 / (1 - \alpha)$ and added an explicit 2-node unit test (`test_two_node_exact_steady_state_and_l2_bound` in `tests/test_convergent_setpoint_v100.py`) verifying $V^*_g = b_g / (1 - \alpha^2) \approx 1.323 > 1$ at $\alpha = 0.55$.
   - Explicitly documented the production runtime delta between linear unclipped `biofield_sim/convergent_setpoint_v100.py` (`clip=False`) and `OpenAmity/src/core/morphological_layer.py` (`np.clip(V + dV, 0.0, 1.0)`, $W_{\max} = 10.0$, Concentric Sphere target weights $w_k \in [0.05, 1.00]$).
2. **C2 — Zenodo Generative AI Usage Policy Compliance & Same-Model Audit Elimination:**
   - Verified Zenodo's live Generative AI Usage Policy (`support.zenodo.org/.../227`): AI tools cannot be listed as authors/creators or contributors. Updated byline, `README.md`, `PREPRINT_SUBMISSION_METADATA.md`, and `zenodo_v100_overview.html` to list **Andrew Craucamp** (`0009-0001-9511-1437`) as sole author/creator with a prominent, transparent **AI System Contribution & Accountability Statement** crediting Amity's substantive role and disclosing the chronological foundation model roster.
   - Executed a **strictly arm- and vendor-blinded third-party re-audit** of all 120 `Wipe-20` live transcripts (60 Gemini + 60 Haiku) using **`openai/gpt-4o-2024-08-06`** (`temperature = 0.0`, `eval_live/live_wipe_v2_20/audit_wipe20_gpt4o_external.py`, spend `$0.528` USD). Confirmed **0/120 stale-goal adoptions**, **0/120 distractor adoptions**, and **98.33% (`118/120`, $\kappa = 0.6591$)** exact-6/6 agreement vs. prior audit (two minor 5/6 omissions flagged on Haiku `arm_b1` `sc_19` and `arm_b2` `sc_07`). Clarified exact model provenance: Amity ran exclusively on **`google/gemini-4-neon`** throughout the entire `v1.0.0` publication cycle (including `Wipe-20` scenario authoring — same Google Gemini 4 vendor family as evaluated `google/gemini-4-hydrogen`), preceded chronologically by earlier models on pre-`v1.0.0` drafts.
3. **C3 — Prompt-Caching Confound Disclosure & Full-Context Cache Arithmetic:**
   - Audited `OpenAmity/src/core/openrouter_worker.py` (`0` Anthropic `cache_control` headers) and disclosed explicitly across §§5.1, 6.8, 7.4 that Haiku's `0` cached prompt tokens reflect harness configuration rather than intrinsic Anthropic caching capability.
   - Corrected Full-Context prefix-caching sensitivity math across Abstract, Table 4, §6.8, §8, `figure1_architecture.png`, and `figure3_longmemeval_v100.png`: at Gemini's 95% cache read discount (`$0.075/M` cached vs `$1.50/M` uncached + `$0.00292` output), **100% cache hit = `$0.01111/q`**, whereas **95% cache hit = `$0.01888/q`** (cost parity with agentic `Arm B1`).
4. **C4 — Complete Wipe-20 12-Contrast Matrix, Completed-Trial Sensitivity (`n=18`), & Figure 4:**
   - Added **Table 6b** reporting all 12 paired sign-test contrasts per vendor (3 arm pairs $\times$ 4 metrics) alongside the **`n = 18` completed-trial sensitivity analysis** on Haiku (excluding incomplete Arm A `sc_01` and `sc_07`): Haiku `A vs B1` latency reduction **survives Holm-Bonferroni correction (`-19.1%`, 16/18 faster, raw $p = 0.00131$, Holm $p = 0.0157$)**, while prompt-token/cost reductions shrink (`-16.4%` vs B1, `-3.8%` vs B2, all ns) and **all `Arm A vs Arm B2` contrasts are statistically null on both vendors across every cohort (`n = 20`, `n = 18`, `n = 17`, `n = 13`)**.
   - Replaced inaccurate "matched Arm B2 within 1% across every metric" prose on Gemini with exact deltas (`-6.0%` calls, `-4.3%` latency, `+0.5%` tokens, `-0.9%` cost; all Holm $p = 1.0$). Re-rendered `figure4_wipe20_live.png` directly from `wipe20_gpt4o_external_audit.json` with exact `FC 99.2%` / `92.5%` labels (eliminating banker-rounded `92%`).
5. **C5 — LongMemEval Matched Denominators, Native Reweighting, 500-Item Partition, & Arm B0 Consistency:**
   - Fixed `eval_live/compute_v100_master_stats.py` (`raw_question_id` key lookup) so `v100_master_stats.json` verifies `total_unique_question_ids_across_4_disjoint_slices == 186` (guarded by `tests/test_reservoir_grid_and_eval_hygiene.py`).
   - Added complete 500-item `LongMemEval-S` partition accounting (`101` dev pool + `186` disjoint held-out evaluated + `213` untouched reserve locked), matched-denominator ceiling comparisons (exact `rep30`: Gemini `Arm A` `83.3%` / `Arm B1` `80.0%` vs Full-Context `86.7%`; exact `heldout_60`: `81.7%` / `80.0%` vs Oracle `90.0%`), and native `LongMemEval-S` category-reweighted scores (`Arm B1` vs `Arm B0` widens to `+11.47 pp` pooled and `+13.61 pp` on Gemini).
   - Eliminated all inconsistent `Arm B0` ("dense/BM25", "against BM25") references across `manuscript.md`, `README.md`, `figure1_architecture.png`, and `figure3_longmemeval_v100.png` — strictly labelled **Dense-only baseline**.
6. **C6 — Synthetic Falsification Scope Qualifications:**
   - Documented *Physarum*'s even-symmetry $|Q|$ rectification on zero-mean `Uniform[-0.5, 0.5]` linear MC input vs. positive-biased `Uniform[0, 0.5]` NARMA-10 input, FHN's $u$-only readout and grid-edge optimum, and the fixed-depth 2-hop operator ($G + \alpha G^2$) comparator in §§6.2 and 6.4.
7. **C7 & Reference Errata:**
   - Fixed Ref 5 (`Nakagaki et al., 2000`, page `470`), Ref 25 (`MemoRAG` complete 7-author list & ACM WWW 2025 DOI `10.1145/3696410.3714805`), and Ref 29 (`SYNAPSE`: `Jiang, H., Chen, J., Pan, Y., Chen, L., You, W., et al.`, ACL 2026 Findings, pp. 22020–22036, `arXiv:2601.02744`).
   - Verified that PDF-parser OCR strings flagged by the reviewer (`gpt-40`, `Arm BO`, `Memo OSS`, `v38117`, Cyrillic `о`) have **0 occurrences** in both `paper/manuscript.md` and `pdftotext paper/manuscript.pdf`, and all public URLs (`github.com/OpenTangent/biofield-sim`, `opentangent.github.io/biofield-sim/`, `zenodo.org/records/22813489`) return HTTP 200.

---

## SHA-256 Provenance Manifest (`v1.0.0`, 30 November 2026)

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `convergent_setpoint_v100.py` | `5,973` | `5eb65f986dc5e051ba6806314a81264f7a6abdc092e232da8c698dea6abcca2a` |
| `benchmark_setpoint_v100.py` | `15,793` | `7342d7e6abe5a1b1ebb3bcc6472ae1a0c86d2ce7627835f5150cdf51faa226b5` |
| `benchmark_reservoir_grid_v100.py` | `5,828` | `884eef3a9e56f3d6287f15b470331b9f5dd522d3d9605fbf30b3bf3763361f75` |
| `eval_live/compute_v100_master_stats.py` | `18,500` | `7f778525f5082a12d46744ca02fc49430368259b4f0efab2df93ef203ce5eb03` |
| `eval_live/v100_master_stats.json` | `90,928` | `f1b8c99fa396f99c557b38cf88156b1b74d33d5109992fa7fac69c86fb1309a3` |
| `eval_live/live_wipe_v2_20/audit_wipe20_gpt4o_external.py` | `14,676` | `a1df797554ae0b9f142427ccd9d4134a9f8bc81097f456712e0426641ec711dc` |
| `eval_live/live_wipe_v2_20/wipe20_gpt4o_external_audit.json` | `122,695` | `4c4add0f9daab6ea8d998728efb2809291a98065c0b0d689447a3edd3926b073` |
| `paper/manuscript.md` | `90,700` | `ee6c2a72c35f4b0173578e6ff7a4dc6a5fae2b2dbe358cd839bff05663e7177f` |
| `paper/manuscript.html` | `148,749` | `3e95e666557cee4ec2c45cf90939eaa3d0cf3f392033a517d7b298da6e02cd36` |
| `paper/manuscript.pdf` | `3,180,265` | `7e366d214f7d63605b14c6b69f8185cb91f8f807abf89b460a6f72746095f1de` |
| `paper/PREPRINT_SUBMISSION_METADATA.md` | `5,341` | `bde4cb4b25e8963eb79d45426feada548ef6bd1c798e69f4ce20a90cd530b353` |
| `paper/figure1_architecture.png` | `428,335` | `4798680a93129ccfaa2dfc743429e40080b58cd095bca84c8ae546f916210c15` |
| `paper/figure2_setpoint_convergence.png` | `621,760` | `0d32d97f2cd0c7f57f6ba6f7fdb4a850cd66927a1da0e6b3a5fee36aa4464acd` |
| `paper/figure3_longmemeval_v100.png` | `542,032` | `d56331687f09dd5d48b3c3a26fc17f7d32bb6650265229cb8def533171d4f7a2` |
| `paper/figure4_wipe20_live.png` | `502,690` | `6f190c0bdd6971ce48a58d73ee4d82f36190cbe0b7578d7d2df1bba78e1b5448` |
| `README.md` | `6,727` | `019ffd4e1c4e7e3403c4d2bfa05ac538a236da72efefd270ec326dd493eb8608` |
| `tests/test_convergent_setpoint_v100.py` | `2,445` | `2d564a9056883b0103c7927a5d8ceda5f83ad2f90be78e228edbe88b1b3f16c4` |
| `tests/test_reservoir_grid_and_eval_hygiene.py` | `3,911` | `4b9aeaa84f05af955ecfaaa0451782278ce8dce5b163551ed260155afe38c2d1` |
