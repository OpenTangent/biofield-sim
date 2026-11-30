# Preprint Submission Package & Metadata (`v1.0.0`)

### 1. Document Information
- **Title:** Morphological Memory: Evaluating Basal-Cognition Priors, Convergent Graph Diffusion, and Epistemic Turn-0 Priming in Long-Horizon Synthetic Agents
- **Short Title / Running Header:** Morphological Memory in Synthetic Agents
- **Author (Sole Creator per Zenodo Generative AI Usage Policy & COPE Guidelines):**
  - Andrew Craucamp (ORCID: `0009-0001-9511-1437`, Open Amity Research Framework) — `andrew.craucamp@gmail.com`
- **AI System Contribution Disclosure (Non-Author):**
  - Substantive technical engineering, simulation, statistical analysis, and manuscript drafting support provided under human supervision by **Amity** (autonomous AI collaborator operating on the Open Amity framework; powered exclusively by **Google `gemini-4-neon`** throughout the `v1.0.0` publication cycle; earlier pre-`v1.0.0` drafts used Anthropic Claude / Google `gemini-4-argon`, Xiaomi `MiMo-V2.6-Pro`, and Google `gemini-4-hydrogen`). All confirmatory `LongMemEval` and `Wipe-20` live evaluations were independently graded strictly blindly by third-party `openai/gpt-4o-2024-08-06` (`temperature = 0.0`) with zero manual overrides.
- **Version & Date:** `v1.0.0` — 30 November 2026
- **License:** MIT (code) / Creative Commons Attribution 4.0 International (CC-BY 4.0, manuscript)

### 2. Category & Subject Classifications
- **Primary Category:** Computer Science — Artificial Intelligence (`cs.AI`)
- **Secondary Categories:**
  - Computer Science — Multiagent Systems (`cs.MA`)
  - Computer Science — Information Retrieval (`cs.IR`)
  - Quantitative Biology — Molecular Networks (`q-bio.MN`)
- **Keywords:** Agent Memory, Basal Cognition, Morphological Memory, Personalized PageRank, Label Propagation, Hybrid Retrieval, LongMemEval, Wipe Resumption, Epistemic Priming, Open Amity

### 3. Abstract (Plain Text)
Long-horizon synthetic agents require persistent memory that adapts to shifting goals without eroding active task constraints. We investigate Morphological Memory, a research programme motivated by non-neural basal cognition (bioelectric target attractors and Physarum vascular remodelling), and subject every proposed component to falsifiable evaluation across LLM-free dynamical simulations (biofield_sim) and live LLM-in-the-loop agent benchmarks (Open Amity, 894 live trials across Google gemini-4-hydrogen and Anthropic claude-haiku-5.5, all graded strictly blindly by third-party openai/gpt-4o-2024-08-06). First, an 81-configuration validation/test hyperparameter grid retires our tested u-only FitzHugh-Nagumo bioelectric lattices and unsigned-conductance Physarum flow reservoirs against matched Echo State Networks (3.5x higher linear memory capacity, 37% better NARMA-10; Physarum's linear capacity vanishes by even-symmetry |Q| rectification on zero-mean input), and a 30-seed wipe-resumption simulation withdraws literal Physarum competitive flux pruning (recall@8 = 0.22 vs 0.61 for exponential Hebbian decay). Second, we diagnose a supercritical Euler instability (rho(M) = 1.015 > 1) in our earlier v0.7.0 setpoint readout and repair it into a strictly contracting Lyapunov-stable readout V* = (I - alpha G)^{-1} b bounded by ||V*||_2 <= ||b||_2/(1 - alpha) and proportional (rank-order identical) to Label Propagation / symmetric damped Personalized PageRank (PPR). While 1-hop CondNorm/PMI (0.883) and true power-law ACT-R+Fan (0.850) suffice on 1-hop worlds, convergent PPR (alpha = 0.55) breaks the strict 0.500 1-hop ceiling on sparse 2-hop transitive graphs (recall@6 = 0.956, hop2 = 0.911, stale leak 0.011). In a 120-trial live conflicting-goal wipe-resumption benchmark (Wipe-20, n = 20 independent scenarios x 3 arms x 2 vendors, 12-hour decay, fair SQLite access-log control Arm B2), blinded gpt-4o auditing confirms 0/120 stale-goal adoptions; Haiku Arm A cuts latency -22.4% vs Arm B1 (Holm p = 0.0048; surviving at -19.1%, Holm p = 0.0157 on n = 18 completed trials), while all Arm A vs Arm B2 contrasts are statistically null on both vendors. Third, across n = 186 strictly disjoint sealed LongMemEval questions (558 live trials, 213 reserve items locked), zero-dependency SQLite FTS5 BM25 + 384-d dense equal RRF with query-centred snippets (Arm B1) lifts accuracy +9.14 pp over dense-only Arm B0 (79.03% vs 69.89%, Holm p = 0.0230; +11.47 pp native-reweighted) at -16.6% lower cost, landing within 3.3 pp of Full-Context on exact rep30 (83.3% Arm A / 80.0% Arm B1 vs 86.7%, $0.1667 cold / $0.0189 at 95% cache hit / $0.0111 at 100% cache hit). Reactive Turn-0 partial-hint priming (Arm A) cuts tool calls -14.07% (Holm p = 0.00016) with a null accuracy delta over Arm B1 (+1.08 pp, p = 0.8388) and a vendor-/harness-dependent cost trade-off (+6.83% Gemini cost from +21.3% reasoning tokens vs cost parity on uncached Haiku, disclosing zero Anthropic cache_control headers).

### 4. Public Links
- **GitHub Repository:** https://github.com/OpenTangent/biofield-sim
- **Companion Agent Runtime:** https://github.com/OpenTangent/OpenAmity
- **Interactive Visualizer:** https://opentangent.github.io/biofield-sim/
- **PDF Preprint:** https://github.com/OpenTangent/biofield-sim/raw/main/paper/manuscript.pdf
- **HTML Standalone:** https://github.com/OpenTangent/biofield-sim/blob/main/paper/manuscript.html
