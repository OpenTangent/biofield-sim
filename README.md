# biofield-sim — Morphological Memory Simulation & Live Evaluation Suite (`v1.0.0`)

Companion code, simulation benchmarks, non-leaking live-agent evaluation summaries, and reproducible preprint (`paper/manuscript.md` / `paper/manuscript.pdf`) for:

> **Morphological Memory: Evaluating Basal-Cognition Priors, Convergent Graph Diffusion, and Epistemic Turn-0 Priming in Long-Horizon Synthetic Agents**  
> **Authors:** Amity & Andrew Craucamp (ORCID: [0009-0001-9511-1437](https://orcid.org/0009-0001-9511-1437)) — Open Amity Research Framework, `v1.0.0`, 29 November 2026  
> **Companion Agent Runtime:** [OpenTangent/OpenAmity](https://github.com/OpenTangent/OpenAmity)  
> **Interactive Browser Visualizer:** [opentangent.github.io/biofield-sim](https://opentangent.github.io/biofield-sim/)

---

## Core Empirical Results (`v1.0.0`, Reproducible from Versioned Exports)

1. **Continuous Reservoirs Formally Retired (`benchmark_reservoir_grid_v100.py`):** Across a predeclared 81-configuration validation/test grid (3 validation seeds, 5 disjoint test seeds), a matched $N=64$ Echo State Network beats tuned FitzHugh-Nagumo bioelectric lattices and *Physarum* flow reservoirs by **3.5× on linear memory capacity** (`9.74` vs `2.74` and `0.02`) and **37% on NARMA-10** (`0.485` vs `0.772` and `0.780`).
2. ***Physarum* Competitive Flux Pruning Withdrawn (`benchmark_wipe_v060.py`):** In a 30-seed LLM-free wipe-resumption benchmark, exponential Hebbian decay achieves `recall@8 = 0.61` vs `0.25` for semantic cosine FLAT retrieval, whereas literal Tero et al. (2010) *Physarum* flux pruning over-prunes multi-constraint sets (`0.22`) and is withdrawn.
3. **Mathematical Stabilization of Goal-Conditioned Setpoint Readout (`convergent_setpoint_v100.py`, `benchmark_setpoint_v100.py`):** Repairs a supercritical Euler instability ($\rho(M) = 1.015 > 1$, collapsing to `recall@8 = 0.004` at $K=200$) in `v0.7.0` into a strictly contractive, Lyapunov-stable readout ($\alpha = \ell/(\gamma+\delta) < 1$, $\rho(M) < 1$) algebraically identical to Label Propagation (Zhou et al., 2003) / symmetric damped Personalized PageRank (Haveliwala, 2002). On 1-hop worlds, 1-hop CondNorm/PMI (`0.883`) and true power-law ACT-R+Fan (`0.850`) suffice; on sparse 2-hop transitive dependency graphs, 1-hop baselines cap strictly at `0.500` (`hop2 = 0.000`), whereas **Convergent PPR ($\alpha = 0.55$, $\rho = 0.971$)** converges monotonically to exact $V^*$ at **`recall@6 = 0.956` (`hop2 = 0.911`, stale leak `0.011`)**.
4. **Zero-Pseudoreplication `LongMemEval` Ablation (`eval_live/v100_master_stats.json`, $n = 186$ Disjoint Questions, 558 Live Trials, Official `openai/gpt-4o-2024-08-06` Judge, Zero Manual Overrides):**
   - **Arm B1 (FTS5 BM25 + 384-d Dense Equal RRF + Query-Centred Snippets) vs. Arm B0 (Dense/BM25 Base):** **`+9.14 pp`** (`79.03%` vs `69.89%`, `+29/-12`, exact McNemar $p = 0.0115$, **Holm $p = 0.0230$**) at `-16.6%` lower unit cost (`$0.01456` vs `$0.01745`).
   - **Arm A (Reactive Turn-0 Partial-Hint Priming + RRF) vs. Matched Arm B1:** **Null accuracy delta (`80.11%` vs `79.03%`, `+1.08 pp`, `+13/-11`, $p = 0.8388$; exact `81.41%` tie on Gemini $n = 156$)**, significant **`-14.07%` tool-call reduction** (`1.84` vs `2.14`, **Holm $p = 0.00016$**), and a vendor-split economic trade-off: `+6.83%` higher USD cost on Gemini (`+21.3%` reasoning tokens, $p = 4 \times 10^{-5}$) vs. `-25.4%` calls (Holm $p = 0.0125$), `-11.5%` latency (raw $p = 0.0152$), and cost parity (`-0.75%`) on disjoint Claude Haiku 5.5 ($n = 30$).
   - **Gemini Ceilings (`fullcontext_oracle_summary.json`):** Full-Context `86.7%` (`$0.1667` cold uncached / `~$0.0111` at 95% prefix cache); Oracle `90.0%` (`$0.0104`).
   - **Reserve Hygiene:** 213 untouched `LongMemEval` held-out items remain strictly locked outside version control.
5. **Live Conflicting-Goal Wipe-Resumption (`eval_live/live_wipe_v2_20/`, $n = 20$ Independent Scenarios $\times$ 3 Arms $\times$ 2 Vendors = 120 Live Trials):** Evaluates Hybrid RRF (**Arm B1**), fair chronological SQLite Access Log (**Arm B2**), and Convergent PPR $\alpha = 0.55$ (**Arm A**) under 12-hour (76.3%) exponential decay, shared-subsystem rule conflicts, and matched `reasoning.effort = "low"`. Zero true stale-goal adoptions occurred across all 120 trials; Haiku Arm A cut latency `-22.4%` (Holm $p = 0.0048$) and cost `-20.7%` (with 2/20 incomplete responses), while Gemini hit `100%` fidelity across all 3 arms with Arm A matching Arm B2 within 1% and adding `+8.6%` prompt tokens over Arm B1 (Holm $p = 0.0048$).

---

## Reproducing Locally

```bash
# Run full unit, stability, and anti-leakage regression suite
python3 -m pytest -v

# Reproduce §6.2 81-configuration reservoir grid
python3 benchmark_reservoir_grid_v100.py

# Reproduce §6.4 convergent PPR vs. legacy unstable Euler & 1-hop/ACT-R baselines (~7s CPU)
python3 benchmark_setpoint_v100.py

# Render manuscript HTML & A4 PDF (requires pandoc + Playwright Chromium)
python3 scripts/render_paper.py --chromium /usr/bin/google-chrome
```

---

## Repository Hygiene & Provenance

- Sealed `LongMemEval` answer keys (`*_sealed_key.json`), scrubbed raw prompt dumps, API keys, and the 213 untouched reserve items are strictly excluded from version control and checked automatically by `tests/test_reservoir_grid_and_eval_hygiene.py`.
- Full SHA-256 provenance manifests and point-by-point revision audits are archived in `paper/REVISION_AUDIT_2026-11-29.md`.
