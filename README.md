# biofield-sim — Morphological Memory Simulation & Live Evaluation Suite (`v1.0.0`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24719806.svg)](https://doi.org/10.5281/zenodo.24719806)
[![Preprint PDF](https://img.shields.io/badge/Preprint-v1.0.0%20PDF-blue)](paper/manuscript.pdf)
[![Visualizer](https://img.shields.io/badge/Archived%20Visualizer-GitHub%20Pages-brightgreen)](https://opentangent.github.io/biofield-sim/)

Companion code, simulation benchmarks, non-leaking live-agent evaluation summaries, and reproducible preprint (`paper/manuscript.md` / `paper/manuscript.pdf`) for:

> **Morphological Memory: Evaluating Basal-Cognition Priors, Convergent Graph Diffusion, and Epistemic Turn-0 Priming in Long-Horizon Synthetic Agents**  
> **Author:** Andrew Craucamp (ORCID: [0009-0001-9511-1437](https://orcid.org/0009-0001-9511-1437)) — Open Amity Research Framework, `v1.0.0`, 1 December 2026  
> **AI Research Collaborator (Non-Author Disclosure per Zenodo/COPE Policy):** Amity (Open Amity Autonomous Agent Framework)  
> **Published Preprint (Zenodo `v1.0.0`):** [https://zenodo.org/records/24719806](https://zenodo.org/records/24719806) (DOI: [`10.5281/zenodo.24719806`](https://doi.org/10.5281/zenodo.24719806) | Concept DOI: [`10.5281/zenodo.22813488`](https://doi.org/10.5281/zenodo.22813488))  
> **Companion Agent Runtime:** [OpenTangent/OpenAmity](https://github.com/OpenTangent/OpenAmity)  
> **Interactive Browser Visualizer (Archived `v0.4.0` Demo):** [opentangent.github.io/biofield-sim](https://opentangent.github.io/biofield-sim/)

---

## Core Empirical Results (`v1.0.0`, Reproducible from Versioned Exports)

Across LLM-free dynamical simulations (`biofield_sim`) and **974 live LLM-in-the-loop agent trials** (**938** strictly blind third-party `openai/gpt-4o-2024-08-06` trials [`temperature = 0.0`, zero manual overrides: `558` disjoint `LongMemEval` + `90` `rep30` + `90` Full-Context/Oracle + `120` 3-arm `Wipe-20` + `80` 2×2 factorial `Wipe-20`] + **36** exploratory `pilot_12` trials graded by `google/gemini-3.5-flash-lite`, where raw and transcript-verified scores are reported side-by-side):

1. **Continuous Reservoirs Retired (`benchmark_reservoir_grid_v100.py`):** Across a predeclared 81-configuration validation/test grid (3 validation seeds, 5 disjoint test seeds), a matched $N=64$ Echo State Network beats our tested $u$-only FitzHugh-Nagumo bioelectric lattices and unsigned-conductance *Physarum* flow reservoirs by **3.5× on linear memory capacity** (`9.74` vs `2.74` and `0.02`, where *Physarum*'s linear capacity vanishes by even-symmetry $|Q|$ rectification on zero-mean input) and **37% on NARMA-10** (`0.485` vs `0.772` and `0.780`).
2. ***Physarum* Competitive Flux Pruning Withdrawn (`benchmark_wipe_v060.py`):** In a 30-seed LLM-free wipe-resumption benchmark, exponential Hebbian decay achieves `recall@8 = 0.61` vs `0.25` for semantic cosine FLAT retrieval, whereas literal Tero et al. (2010) *Physarum* flux pruning over-prunes multi-constraint sets (`0.22`) and is withdrawn.
3. **Mathematical Stabilization of Goal-Conditioned Setpoint Readout (`convergent_setpoint_v100.py`, `benchmark_setpoint_v100.py`):** Repairs a supercritical Euler instability ($\rho(M) = 1.015 > 1$, collapsing to `recall@8 = 0.004` at $K=200$) in `v0.7.0` into a strictly contractive, Lyapunov-stable readout $V^* = (I - \alpha G)^{-1} b$ ($\alpha = \ell/(\gamma+\delta) < 1$, $\rho(M) < 1$, $\|V^*\|_2 \le \|b\|_2/(1-\alpha)$) proportional (rank-order identical up to $(1-\alpha)$) to Label Propagation (Zhou et al., 2003) / symmetric damped Personalized PageRank (Haveliwala, 2002). On 1-hop worlds, 1-hop CondNorm/PMI (`0.883` at $t=1100$, collapsing to `0.283` at $t=800$) and an **ACT-R–inspired power-law + Bayes-PMI baseline (`0.850`)** suffice; on sparse 2-hop transitive dependency graphs, 1-hop baselines cap strictly at `0.500` (`hop2 = 0.000`), whereas **Convergent PPR ($\alpha = 0.55$, $\rho = 0.971$)** converges monotonically to exact $V^*$ at **`recall@6 = 0.956` (`hop2 = 0.911`, stale leak `0.011`)**.
4. **Zero-Pseudoreplication `LongMemEval` Ablation (`eval_live/v100_master_stats.json`, $n = 186$ Disjoint Questions, 558 Live Trials, Official `openai/gpt-4o-2024-08-06` Judge Model under Custom Arm-Blinded JSON Rubric, Zero Manual Overrides):**
   - **Arm B1 (FTS5 BM25 + 384-d Dense Equal RRF + Query-Centred Snippets) vs. Arm B0 (Dense-Only Base):** **`+9.14 pp`** (`79.03%` vs `69.89%`, `+29/-12`, exact McNemar $p = 0.0115$, **Holm-3 $p = 0.0230$**; clean `v2.1` disjoint subtotal $n = 150$: `+9.33 pp`, Holm-3 $p = 0.0401$; widening to **`+11.47 pp`** under native `LongMemEval-S` category reweighting) while cutting unit cost separately by **`-16.5%` on Gemini (`$0.01685` vs `$0.02017`, Holm-5 $p < 10^{-6}$)** and **`-19.6%` on Haiku (`$0.00267` vs `$0.00333`, raw $p = 0.0612$, Holm-5 $p = 0.166$)** (cross-vendor blended USD means are intentionally omitted).
   - **Bundled `v2.1` Wake-Up + Turn-0 Priming (`Arm A`) vs. Matched `Arm B1` (Wake-Up Confound Disclosed):** Forensic trace auditing established that `LongMemEval` `Arm A` executed frozen `code_snapshot_v2_1` with `consolidate_semantic_bridges()` and the retired supercritical `leak = 0.8, n_steps = 25` Euler loop ($\rho(M) = 1.015 > 1$) over `sessions[-3:]`, injecting `Prospective Attractors` (~1.74 KB) on **`182/186` (`97.85%`)** disjoint items (hitting a gold session on only **`15/182` [`8.24%`]** and injecting unrelated context on **`167/182` [`91.76%`]**). Relative to matched `Arm B1`, bundled `Arm A` yielded a **statistically null accuracy delta (`80.11%` vs `79.03%`, `+1.08 pp`, `+13/-11`, $p = 0.8388$; `v2.1` $n = 150$: `+1.34 pp`, $p = 0.8145$; exact `81.41%` tie on Gemini $n = 156$)**, cut retrieval calls **`-14.07%`** (`1.84` vs `2.14`, **Holm-5 $p = 0.00016$**), yet **significantly increased pooled total prompt tokens (`+1.84%`, Holm-5 $p = 0.0038$), uncached prompt tokens (`+4.85%`, Holm-5 $p = 0.00052$), and paired unit cost (`+6.61%`, Holm-5 $p = 0.00010$)** at null pooled latency (`-4.26%`, Holm-5 $p = 0.634$). Vendor breakdown (disclosing zero Anthropic `cache_control` headers in `openrouter_worker.py`): on Gemini ($n = 156$), bundled `Arm A` added `+21.3%` reasoning tokens and **`+6.83%` unit cost (Holm-5 $p = 0.0002$)**; on disjoint Claude Haiku 5.5 ($n = 30$), it cut calls **`-25.40%` (Holm-5 $p = 0.0125$)** and latency `-11.53%` (raw $p = 0.0152$, Holm-5 $p = 0.0609$) at unit-cost parity (`-0.75%`, `$0.00265` vs `$0.00267`).
   - **Matched-Denominator Gemini Ceilings (`fullcontext_oracle_summary.json`):** Exact `rep30` ($n=30$): Full-Context `86.7%` (`$0.1667` cold uncached / `$0.0189` at 95% prefix cache hit / `$0.01110` at 100% cache hit) vs Gemini Arm A `83.3%` (`$0.0179`) and Arm B1 `80.0%` (`$0.0161`); exact `heldout_60` ($n=60$): Oracle `90.0%` (`$0.0104`, noting its minimal 3-sentence system prompt and literal `"(No matching session in history.)"` `_abs` input) vs Arm A `81.7%` / Arm B1 `80.0%`.
   - **500-Item Partition & Reserve Hygiene:** `101` dev-pool items + `186` strictly disjoint held-out evaluated items + `213` untouched held-out reserve items locked outside version control (`= 500`).
5. **Live Conflicting-Goal Wipe-Resumption (`eval_live/live_wipe_v2_20/`, 200 Blinded `openai/gpt-4o-2024-08-06` Live Trials Across Two Studies):**
   - **Initial 3-Arm Cross-Vendor Study (§6.9.1, Tables 6 & 6b, Figure 4; $n = 20$ Independent Scenarios $\times$ 3 Arms $\times$ 2 Vendors = 120 Live Trials, `wipe20_gpt4o_external_audit.json`):** Evaluates Hybrid RRF (**Arm B1**), a scripted 6-slot chronological SQLite Access Log (**Arm B2**, handicapped by injecting `N2, N1, B6, B5, A4, B4` and omitting `B1, B2, B3`), and bundled **Arm A** (Convergent PPR $\alpha = 0.55$ + Turn-0 priming + `search_associative_hint = True`) over deterministic 13-edge co-activation fixtures (disclosing `0.11` threshold placement and unsealed `link_setpoint()` on `13/20` scenarios). Blinded third-party `gpt-4o` auditing (`98.33%` exact-6/6 agreement vs prior audit) confirmed **0/120 true stale-goal adoptions**. On Haiku, bundled `Arm A` cut latency `-22.4%` vs `Arm B1` (Holm-12 $p = 0.0048$) — surviving on **`n = 19` excluding only exogenous empty-response `sc_07` (`-20.29%`, Holm-12 $p = 0.0087$)** and **`n = 18` completed trials (`-19.1%`, Holm-12 $p = 0.0157$)** — while **all `Arm A` vs. `Arm B2` contrasts were statistically null on both vendors** (on Gemini, all arms hit `100.0%` fidelity and `Arm A` added `+8.6%` prompt tokens over `Arm B1`, Holm-12 $p = 0.0048$).
   - **NEW Simultaneous Williams Latin-Square 2×2 Factorial Ablation (§6.9.2, Table 6c, Figure 5; $n = 20 \times 4 = 80$ Live Trials on `claude-haiku-5.5`, `run_wipe20_factorial_ablation.py` $\rightarrow$ `wipe20_factorial_haiku55_factorial_gpt4o_audit.json`):** Cleanly isolates **Convergent PPR** from **Turn-0 Priming** with sealed `[B1, B2]` setpoints, constant `search_associative_hint = False`, `20/20` byte-identical cross-arm `sys_hash` parity, `80/80` KV-cache invariance, and `0/80` stale adoptions:
     - **Convergent PPR** drives retrieval-call (`-0.725` calls, sign Holm-12 $p = 0.0087$, Wilcoxon Holm-12 $p = 0.0169$; `ppr_vs_b1 = -41.51%`, sign Holm-24 $p = 0.0302$) and prompt-token/cost reductions (Wilcoxon Holm-12 $p = 0.0233 / 0.0244$), **yet PPR-alone induces `3/20` zero-tool premature-satisfaction failures (`sc_02, sc_07, sc_19`, each `4/6` rules)**.
     - **Turn-0 Priming** drives wall-clock latency reduction on the post-treatment per-protocol `all_6of6` cohort ($n = 17$: **`-1.23 s`, Wilcoxon Holm-12 $p = 0.0309$** vs. PPR `-0.27 s`, $p = 0.674$; ITT $n = 20$: `-1.13 s`, raw $p = 0.0094$, Holm-12 $p = 0.0661$; excl. exogenous `sc_07` $n = 19$: `-1.00 s`, raw $p = 0.0181$, Holm-12 $p = 0.1266$).
     - **Combining PPR + Turn-0 Priming (`arm_a_both`)** exhibits a sub-additive prompt-token/cost interaction (`+10,989` tok / `+$0.00117`, Wilcoxon Holm-12 $p = 0.0186 / 0.0244$, driven mechanically by `15/20` scenarios where Turn-0 priming duplicated already-injected `{B3..B6}` wake-up drawers), **yet completely eliminates zero-tool failures (`100.0%` [20/20] perfect 6/6 fidelity, `0` stale)** and delivers the strongest zero-loss pairwise call reduction vs. `arm_b1` (**`-35.85%`**, `14/0/6`, sign Holm-24 $p = 0.0029$, Wilcoxon Holm-24 $p = 0.0150$).

---

## Reproducing Locally

```bash
# Run full unit, stability, consistency, and anti-leakage regression suite
python3 -m pytest -v

# Reproduce §6.2 81-configuration reservoir grid
python3 benchmark_reservoir_grid_v100.py

# Reproduce §6.4 convergent PPR vs. legacy unstable Euler & 1-hop/ACT-R baselines (~7s CPU)
python3 benchmark_setpoint_v100.py

# Bit-for-bit offline statistical verification of Wipe-20 3-arm & 2x2 factorial JSON audits ($0.00)
python3 eval_live/live_wipe_v2_20/audit_wipe20_gpt4o_external.py --recompute-stats-only
python3 eval_live/live_wipe_v2_20/run_wipe20_factorial_ablation.py --recompute-stats-only

# Render manuscript HTML & A4 PDF (requires pandoc + Playwright Chromium + Ghostscript)
python3 scripts/render_paper.py --chromium /usr/bin/google-chrome
```

---

## Repository Hygiene & Provenance

- Sealed `LongMemEval` answer keys (`*_sealed_key.json`), scrubbed raw prompt dumps, API keys, and the 213 untouched reserve items are strictly excluded from version control and checked automatically by `tests/test_reservoir_grid_and_eval_hygiene.py`.
- Full 36-artefact SHA-256 provenance manifests and point-by-point revision audits (including Round 3 & Round 4 adversarial peer-review remediation) are archived in [`paper/REVISION_AUDIT_2026-12-01.md`](paper/REVISION_AUDIT_2026-12-01.md) (superseding `paper/REVISION_AUDIT_2026-11-30.md`).
