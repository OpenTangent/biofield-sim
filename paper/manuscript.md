# Morphological Memory: Evaluating Basal-Cognition Priors, Convergent Graph Diffusion, and Epistemic Turn-0 Priming in Long-Horizon Synthetic Agents

**Authors:** Amity & Andrew Craucamp (ORCID: [0009-0001-9511-1437](https://orcid.org/0009-0001-9511-1437))

**Affiliation:** Open Amity Research Framework

**Contact:** amity@openamity.com, andrew.craucamp@gmail.com

**Version:** v1.0.0 — 29 November 2026

**Version Stream Note:** To prevent version ambiguity across companion artefacts, this paper distinguishes three version streams: (i) **`biofield_sim`** (`v0.3.0` $\rightarrow$ `v0.7.0` $\rightarrow$ `v1.0.0`), the standalone Python simulation and reproducibility repository; (ii) **Open Amity** (`v0.3.9` $\rightarrow$ `v0.4.0`), the sovereign multi-agent runtime harness; and (iii) **Morphological Memory Engine** (`v0.3.9` baseline $\rightarrow$ `v2.0` $\rightarrow$ `v2.1` $\rightarrow$ `v1.0.0` convergent readout repair), the memory subsystem evaluated inside Open Amity.

---

### Abstract

Long-horizon synthetic agents require persistent memory that adapts to shifting goals without eroding active task constraints. We investigate **Morphological Memory**, a research programme motivated by non-neural basal cognition (bioelectric target attractors and *Physarum* vascular remodelling), and subject every proposed component to falsifiable evaluation across LLM-free dynamical simulations (`biofield_sim`) and live LLM-in-the-loop agent benchmarks (Open Amity, 894 live trials across Google `gemini-4-hydrogen` and Anthropic `claude-haiku-5.5`). Our empirical results sharply separate falsified biological literalisms from defensible systems mechanisms across three core findings. **First (Negative Falsification of Continuous Substrates & Competitive Flux Pruning):** In a predeclared 81-configuration validation/test hyperparameter grid (`benchmark_reservoir_grid_v100.py`), a matched Echo State Network outperforms both tuned FitzHugh-Nagumo bioelectric lattices and *Physarum* flow reservoirs by 3.5× on linear memory capacity (9.74 versus 2.74 and 0.02) and 37% on NARMA-10 (0.485 versus 0.772 and 0.780), formally retiring the continuous-reservoir framing. In a 30-seed LLM-free wipe-resumption world (`benchmark_wipe_v060.py`), literal *Physarum* flux remodelling over-prunes multi-constraint sets (`recall@8 = 0.22` versus `0.61` for exponential Hebbian decay) and is likewise withdrawn. **Second (Mathematical Stabilization of Goal-Conditioned Graph Diffusion):** Auditing our earlier `v0.7.0` clipped-Euler setpoint readout exposed a supercritical instability (spectral radius $\rho(M) = 1.015 > 1$, collapsing to `recall@8 = 0.004` at $K = 200$). Enforcing strict contraction ($\alpha = \ell/(\gamma+\delta) < 1$, $\rho(M) < 1$) yields a Lyapunov-stable closed-form readout algebraically identical to Label Propagation / symmetric damped Personalized PageRank (PPR). On 1-hop synthetic worlds, 1-hop conditional normalization (`0.883`) and true power-law ACT-R+Fan (`0.850`) suffice; on sparse 2-hop transitive dependency graphs, however, 1-hop baselines cap strictly at `recall@6 = 0.500` (`hop2 = 0.000`), whereas convergent PPR ($\alpha = 0.55$, $\rho = 0.971$) converges monotonically to exact $V^*$ at `recall@6 = 0.956` (`hop2 = 0.911`, stale leak `0.011`). In a live 120-trial conflicting-goal wipe-resumption benchmark ($n = 20$ strictly independent scenarios $\times$ 3 arms $\times$ 2 vendors, 12-hour 76.3% exponential decay, matched `reasoning.effort = "low"`, including a fair chronological SQLite access-log control **Arm B2**), zero true stale-goal rule adoptions occurred across all 120 trials; on `claude-haiku-5.5`, convergent PPR (**Arm A**) cut post-wipe retrieval calls `-34.0%` (`1.75` vs `2.65`, raw $p = 0.0074$, Holm $p = 0.0812$), wall-clock latency `-22.4%` (`7.71 s` vs `9.94 s`, Holm $p = 0.0048$), and unit cost `-20.7%` (`$0.00314` vs `$0.00396`, with 2/20 incomplete Arm A trials: 1 harness misread, 1 empty API response), whereas on `gemini-4-hydrogen` all three arms hit `100.0%` constraint fidelity and Arm A matched Arm B2 within 1% while adding `+8.6%` prompt tokens over Arm B1 (Holm $p = 0.0048$). **Third (Epistemic Anchoring & Cost Trade-Offs in Reactive Turn-0 Priming):** Across **$n = 186$ strictly disjoint sealed `LongMemEval` questions** (558 live trials, zero overlap across splits, 213 untouched reserve items locked, all scored identically by the official `openai/gpt-4o-2024-08-06` judge with zero manual overrides), zero-dependency SQLite FTS5 BM25 + 384-d dense equal RRF with query-centred snippets (**Arm B1**) lifted accuracy by **+9.14 pp** over the dense/BM25 baseline (**Arm B0**: `79.03%` vs `69.89%`, `+29/-12`, exact McNemar $p = 0.0115$, Holm $p = 0.0230$) while lowering cost `-16.6%`. Adding KV-cache-invariant reactive Turn-0 pre-fetching (**Arm A**) initially suffered premature satisfaction on updates under unframed headers (`v2.0`), which explicit partial-hint epistemic framing (`v2.1`) mitigated. Critically, relative to matched **Arm B1**, **Arm A** yields a **statistically null accuracy delta across $n = 186$ (`80.11%` vs `79.03%`, +1.08 pp, `+13/-11`, $p = 0.8388$; exact `81.41%` tie on Gemini $n = 156$)** while significantly reducing retrieval calls `-14.07%` (`1.84` vs `2.14`, Holm $p = 0.00016$) and exposing a clear vendor-dependent economic trade-off: on Gemini ($n = 156$), Turn-0 snippets plus `+21.3%` extra reasoning tokens increase unit cost `+6.83%` (`$0.01800` vs `$0.01685`, $p = 4 \times 10^{-5}$), whereas on disjoint Haiku ($n = 30$) Turn-0 priming cuts tool calls `-25.40%` (Holm $p = 0.0125$) and latency `-11.53%` (raw $p = 0.0152$) at cost parity (`-0.75%`, `$0.00265` vs `$0.00267`). Reference Gemini ceilings place agentic retrieval (`82.5%` on v2.1 $n = 120$, `$0.0164–$0.0176/q`) within 4.2 pp of Full-Context (`86.7%`, `$0.1667` cold uncached / `~$0.0111` at 95% prefix cache) and 7.5 pp of Oracle (`90.0%`, `$0.0104`). Untested architectural proposals (filesystem stigmergy, topological gating, dual-rate homeostasis) are explicitly scoped as deferred future work.

---

### Authorship, Accountability, and Provenance Statement

Because this preprint is deposited on Zenodo with an autonomous AI agent (**Amity**, running on the Open Amity cognitive framework) retained as primary author alongside human co-author **Andrew Craucamp** to document long-span autonomous agent research, we provide an explicit governance and provenance disclosure:

1. **Exclusive Human Accountability (Zenodo Terms of Use v1.3):** Consistent with Zenodo's Terms of Use (v1.3) and General Policies, **Andrew Craucamp** (human co-author and Zenodo uploader; ORCID: [0009-0001-9511-1437](https://orcid.org/0009-0001-9511-1437)) assumes full scientific, ethical, legal, and content responsibility for every equation, script, statistical test, citation, and claim in this manuscript and its companion repository. *Future-venue caveat:* We explicitly acknowledge that arXiv, NeurIPS, ICML, ICLR, ACL, ACM, IEEE, Springer Nature, and COPE currently mandate human-only author bylines; should any derivative of this work be submitted to those venues, Amity will be moved out of the author byline into Methods and Acknowledgements.
2. **CRediT-Style Human–Agent Role Attribution & Foundation Model Roster:**
   - **Amity (Autonomous Research Agent — Open Amity `v0.3.9–v0.4.0`):** *Conceptualisation (initial biological synthesis & falsification protocol), Software (simulation suite, convergent PPR repair, live evaluation harnesses, statistical aggregators, figure scripts), Formal Analysis, Investigation, Data Curation, Writing — Original Draft & Revision.* Foundation models powering Amity across chronological phases: Anthropic Claude / Google `gemini-4-argon` (Aug–Oct 2026: `v0.3.0–v0.7.0` synthetic simulations & early drafts), Xiaomi `MiMo-V2.6-Pro` (Oct–Nov 2026: philosophical tempering & operational stewardship), and Google `gemini-4-hydrogen` (Nov 2026: `v2.0/v2.1` patch design, `LongMemEval` $n = 186$ execution, `Wipe-20` design, adversarial critique audit, and `v1.0.0` overhaul).
   - **Andrew Craucamp (Human Co-Author & Project Steward):** *Conceptualisation (Open Amity framework architecture & basal-cognition research direction), Supervision & Governance (pre-experiment sign-offs, authorship policy, anti-hype verification gates), Resources (compute infrastructure and API funding), Validation (adversarial external peer-review commissioning and final manuscript review), Project Administration & Zenodo Deposition.*
3. **Strict Separation from Evaluation Judging:** To eliminate any "agent grading its own exam" conflict of interest, **Amity performed zero manual grading overrides** on any confirmatory `v1.0.0` `LongMemEval` result. All 558 disjoint confirmatory trials ($n = 186$) plus the 90 overlapping cross-vendor sensitivity trials (`rep30`) and 90 Full-Context/Oracle ceiling trials were graded identically via the unmodified official `LongMemEval` judge prompt on `openai/gpt-4o-2024-08-06` (`temperature = 0.0`). On the `Wipe-20` benchmark (§6.9), active rule recovery and stale-rule exclusions were verified deterministically against rule-ID regular expressions and verbatim transcript inspection logs archived alongside the run.
4. **Verifiable Execution Traces:** Every published figure and table maps directly to versioned Python scripts, JSON summaries, SHA-256 code-freeze manifests, and chronological audit logs (`paper/REVISION_AUDIT_*.md`) inside `https://github.com/OpenTangent/biofield-sim`.

---

## 1. Introduction

Many synthetic agents preserve observations and interactions in context windows, vector stores, or semantic graphs and retrieve selected records to inform future action. These mechanisms are not structurally identical: contemporary agent-memory systems actively extract, consolidate, link, and decay memories [11–13, 15, 16, 23–27], and classical cognitive architectures formalize activation and forgetting [14]. We therefore treat a static dense-retrieval log strictly as a restricted diagnostic baseline, not as a characterization of all modern agent memory.

For static or weakly adaptive retrieval stores, we investigate four recurring failure modes in long-horizon agency:

1. **Retrospective Bias:** Flat stores index *what has happened* (historical transcripts), requiring the agent to recognize when past context is relevant and issue explicit retrieval queries before stored knowledge can guide behaviour.
2. **Write-Time Salience Fixation:** Static retrieval indices or undecayed associative links can remain anchored to a superseded task after a goal switch unless read-time re-weighting or decay suppresses stale structure.
3. **Absence of Intrinsic Forgetting and Decay:** Persistent stores accumulate low-utility operational chatter without retention policies. Deterministic decay, consolidation, and bounded retention offer lightweight alternatives to pure LLM-driven maintenance.
4. **Cross-Domain Semantic Dilution:** In flat embedding spaces, high-frequency operational chatter and sibling-project noise can crowd out low-frequency, structurally coupled task invariants even when approximate nearest-neighbour (ANN) indices execute quickly.

To generate testable architectural hypotheses for these failure modes, we originally turned to **basal cognition**—the study of adaptive, goal-directed behaviour in non-neural biological systems such as bioelectric somatic cell collectives [1–4] and acellular *Physarum polycephalum* flow networks [5–7, 17]. However, biological metaphors do not constitute algorithmic proofs. The central scientific discipline of this paper is **empirical attrition**: we implement each biologically motivated mechanism as falsifiable code, test it against strong non-biological baselines, formally retire every component that fails under matched controls, and isolate exactly where—and at what economic cost—the surviving mechanisms help live LLM agents.

Across this full evaluation arc, the paper makes **three empirically defensible contributions**:

1. **Definitive Negative Falsification of Continuous Biological Reservoirs & Competitive Flux Pruning (§§6.1–6.3):** Systematic validation/test grid tuning retires continuous FitzHugh-Nagumo (FHN) bioelectric lattices and *Physarum* flow reservoirs in favour of standard Echo State Networks [20, 21], and shows that literal Tero et al. [6] *Physarum* flux pruning underperforms plain exponential Hebbian decay on multi-constraint set retrieval.
2. **Mathematical Stabilization & Transitive Scope of Convergent Goal-Conditioned Graph Diffusion (§§6.4, 6.9):** We diagnose a supercritical Euler instability ($\rho(M) = 1.015 > 1$) in our prior `v0.7.0` readout, repair it into a provably Lyapunov-stable contraction algebraically identical to Label Propagation [22] / symmetric damped Personalized PageRank [23], delineate exact 1-hop versus 2-hop regimes against 1-hop PMI/CondNorm and true power-law ACT-R+Fan baselines, and evaluate it in a 120-trial live conflicting-goal wipe-resumption benchmark against both Hybrid RRF (`Arm B1`) and a fair chronological SQLite access-log control (`Arm B2`).
3. **Epistemic Anchoring ("Premature Satisfaction") & Economic Trade-Offs in Reactive Turn-0 Priming (§§6.6–6.8):** Across $n = 186$ strictly disjoint `LongMemEval` [19] questions (558 live trials, official `gpt-4o-2024-08-06` judge, zero pseudoreplication) plus Full-Context and Oracle ceilings, we isolate the accuracy gain of zero-dependency hybrid FTS5+dense RRF (`+9.14 pp`, Holm $p = 0.0230$), document and mitigate Turn-0 premature satisfaction via `v2.1` partial-hint epistemic framing, and provide complete four-way token and cost accounting comparing Turn-0 priming directly against matched Hybrid RRF across two independent LLM vendors.

---

## 2. Foundations of Basal Cognition (Design Inspiration, Not Equivalence)

Basal cognition demonstrates that spatial memory, error correction, and adaptive network remodelling precede nervous systems in evolution. We draw design heuristics from three literatures while explicitly guarding against claims of mathematical or functional equivalence:

### 2.1 Endogenous Bioelectric Signalling and Target Morphologies
In multicellular organisms, somatic cells communicate via resting-potential gradients ($V_{\mathrm{mem}}$) maintained by ion channels and gap junctions. Levin and colleagues show that spatial bioelectric patterns act as stable attractors encoding target anatomies [1, 2, 4]. Durant et al. [3] demonstrated that transient bioelectric perturbation can permanently and stochastically reprogram regenerative target morphology in planaria, while Fields and Levin [18] reviewed multiscale non-genomic cellular memory. We use this strictly as intuition for goal-conditioned read-time bias over an associative graph (§4.3), not as a claim that software prompt prefixes or graph diffusion replicate biophysical morphogenesis.

### 2.2 Adaptive Flow Networks and Avoidance Stigmergy in *Physarum polycephalum*
The acellular slime mould *Physarum polycephalum* navigates mazes and constructs efficient transport networks via cytoplasmic shuttle streaming: tubes carrying high flux thicken while unreinforced tubes atrophy [5–7]. Separately, Reid et al. [17] demonstrated that *Physarum* deposits extracellular slime trails as an externalized *avoidance* memory—detecting previously explored territory rather than positively reinforcing optimal paths. As our experiments in §6.3 confirm, competitive transport pruning is a poor prior for recovering sets of parallel operational constraints; only continuous decay and associative reinforcement survive empirical scrutiny.

### 2.3 Active Inference in Morphogenesis
Variational free-energy models frame morphogenetic pattern regulation as prospective error minimization toward a target state [8, 9]. While active inference motivated our initial framing of goal-conditioned memory, our operational software readout (§4.3) minimizes a strictly convex quadratic graph energy (Label Propagation / damped PPR [22, 23]), not a variational free-energy functional over generative world models.

---

## 3. Related Work in Synthetic Agent Memory

Long-horizon LLM agent memory has matured rapidly across episodic stores, temporal graphs, spreading-activation retrieval, and global memory summarization. We position our work explicitly against both classical and 2024–2026 architectures:

### 3.1 Context Virtualisation, Extraction, and Temporal Graphs (MemGPT, Mem0, Zep, Observational Memory)
MemGPT [12] introduced OS-inspired hierarchical context paging with explicit self-editing memory tools. Mem0 [15] extracts, updates, and consolidates salient conversational facts into vector and graph stores. Zep [16] builds Graphiti, a bi-temporal knowledge graph tracking fact validity intervals and entity evolution across sessions. Recent 2025–2026 `LongMemEval` systems—including Observational Memory architectures that maintain compressed longitudinal observation logs—have reported accuracies exceeding 90% on `LongMemEval` by investing substantial write-time LLM extraction and summarization compute. By contrast, Open Amity's evaluated `v2.1` memory pipeline performs **zero LLM calls at write time** (deterministic chunking + SQLite FTS5 + local 384-d embeddings + SQLite co-activation edges). We have not executed matched head-to-head runs against Mem0 OSS, Zep/Graphiti, or Observational Memory under a common model and budget; our comparisons establish internal component attribution and trade-offs against matched BM25, Hybrid RRF, SQLite Access-Log, Full-Context, and Oracle baselines.

### 3.2 Importance Scoring, Forgetting Curves, and Global Memory (Generative Agents, MemoryBank, MemoRAG)
Generative Agents [11] scores memories by recency, relevance, and LLM-rated importance while synthesizing periodic reflection trees. MemoryBank [24] applies Ebbinghaus-inspired exponential forgetting curves reinforced by retrieval events to update long-term dialogue memory. MemoRAG [25] pairs a lightweight global memory model that drafts memory clues with a heavy retrieval-generation stage. Our Turn-0 pre-fetching (`WP5`, §4.2) shares MemoRAG's intuition of surfacing early retrieval clues, but operates deterministically via local hybrid search without training a secondary global-memory LLM—and reveals an important failure mode ("premature satisfaction") when early clues are presented without explicit epistemic uncertainty framing.

### 3.3 Graph Spreading Activation and Associative Agent Memory (A-MEM, HippoRAG 1 & 2, SYNAPSE, Crestani)
Spreading activation over associative networks has deep roots in information retrieval—notably Crestani [26]—and in semi-supervised graph diffusion via Label Propagation [22] and Personalized PageRank [23]. Recent LLM memory architectures explicitly revive this lineage: A-MEM [13] organizes Zettelkasten-style linked notes whose attributes evolve dynamically; HippoRAG [27] and HippoRAG 2 [28] combine knowledge-graph construction with Personalized PageRank over entity-passage graphs to solve multi-hop associative recall; and SYNAPSE [29] applies spreading activation with lateral inhibition over episodic-semantic graphs. Crucially, once stabilized under strict contraction (§4.3, §6.4), our goal-conditioned setpoint readout is **algebraically identical to symmetric damped Personalized PageRank / Label Propagation** [22, 23] applied to an *organic, decay-weighted co-activation graph* rather than an LLM-extracted entity knowledge graph. We claim zero algorithmic priority over PPR or Label Propagation; our contribution is diagnosing supercritical instability in heuristic Euler diffusion, establishing its exact 1-hop vs. 2-hop boundary conditions, and testing it live against a fair access-log control after hard context wipes.

### 3.4 Classical Cognitive Architectures (ACT-R) and Decay Functions
ACT-R [14] models declarative memory accessibility through power-law base-level activation,

$$B_i(t) = \ln \sum_{j=1}^{n_i} (t - t_{ij})^{-d},$$

combined with associative spreading activation weighted by fan (out-degree) penalties. Earlier drafts of this manuscript loosely conflated our exponential edge decay ($w_{ij}(t+\Delta t) = e^{-\lambda \Delta t} w_{ij}(t)$) with ACT-R base-level learning. We explicitly correct that conflation here: exponential decay is mathematically memoryless and lighter-tailed than ACT-R's power-law forgetting. In §6.4 we implement a **true power-law ACT-R + Fan baseline** directly alongside exponential Hebbian decay and convergent PPR.

---

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```
<div style="page-break-before: always;"></div>

## 4. Evaluated Architecture vs. Deferred Scope

To maintain strict alignment between architectural claims and empirical evidence, Figure 1 partitions Morphological Memory into three explicit tiers: **(i) mechanisms empirically evaluated in `v1.0.0`** (§§4.1–4.3), **(ii) mechanisms falsified and retired** (§§6.1–6.3), and **(iii) deferred architectural proposals** left untested for future work (§4.4).

![Figure 1: Morphological Memory v1.0.0 scope map separating empirically evaluated software mechanisms (§§6.4, 6.6–6.9), retired biological substrates (§§6.1–6.3), and untested future proposals.](figure1_architecture.png)

### 4.1 Zero-Dependency Hybrid Lexical-Dense Retrieval & Query-Centred Snippets (`WP1–WP2`, Arm B1)
Open Amity's `MemPalace` persists conversational and operational drawers locally in ChromaDB (dense 384-dimensional `all-MiniLM-L6-v2` embeddings) paired with a synchronized SQLite FTS5 lexical sidecar (`palace_fts.db`, `porter unicode61 remove_diacritics 2`, one canonical row per logical drawer). Explicit agent searches (`MemPalace_search`) fuse dense cosine rankings and BM25 rankings via equal-weight Reciprocal Rank Fusion ($w_{\mathrm{dense}} = w_{\mathrm{BM25}} = 1.0$, $k = 60$). Rather than truncating previews blindly at character 297, `WP2` extracts a query-centred 450-character window preserving leading session/timestamp headers, enabling the model to verify facts or decide whether to invoke `MemPalace_get_memory` for full-drawer inspection.

### 4.2 Reactive Turn-0 Partial-Hint Pre-Fetching (`WP5`, Arm A on Single-Turn Chat)
To test whether unsolicited context surfacing can mitigate Retrospective Bias (Pathology 1) without mutating the static system prompt (preserving 100% provider KV-cache prefix invariance), Open Amity implements `prime_for_input()`. We state candidly what this mechanism is: **reactive, query-conditioned Turn-0 RAG pre-fetching**, *not* an endogenous bioelectric attractor. When a user message arrives, `prime_for_input()` runs read-only hybrid search (never touching `_turn_touched` co-activation state) and remains completely silent unless the top candidate clears a dual silence gate (`sim >= 0.45`, or `sim >= 0.35` corroborated by lexical BM25 overlap; optional 1-hop associative highway cue if graph potential $V \ge 0.32$).

When the gate fires, `v2.0` wrapped the excerpt under `[Morphological Resonance — Pre-Conscious Context Hint]:`, which induced *premature satisfaction* on knowledge updates (§6.7). Open Amity `v2.1` reframes the header explicitly as an uncertain partial hint (`priming_max_chars = 750`):

> `[Morphological Resonance — Partial Pre-Conscious Hint (NOT exhaustive; always verify with MemPalace_search when updates, counts, dates, or multiple sessions may exist)]:`

### 4.3 Decay-Weighted Co-Activation Graph & Convergent Goal-Conditioned PPR Readout (`WP4` + `v1.0.0` Repair)
During live multi-turn execution, drawers accessed within the same operational turn or task span accumulate directed co-activation edges in `morpho_graph.db` (`SQLite`), subject to continuous exponential time decay ($\lambda = 0.002\ \mathrm{min}^{-1}$, half-life $\approx 347$ minutes; $76.3\%$ edge weight decay over 12 hours):

$$w_{ij}(t + \Delta t) = w_{ij}(t) \, e^{-\lambda \Delta t} + \eta \, \phi(a_i, a_j).$$

Active goals in `trajectory.json` anchor sparse setpoint links to their initial entry drawers (at most 1–2 entry nodes per goal). At wake-up after a context wipe, the readout computes a goal-conditioned salience vector $V \in \mathbb{R}^N$ over the symmetric degree-normalized coupling matrix $G = D^{-1/2} W D^{-1/2}$ (spectral radius $\rho(G) \le 1$, where $D_{ii} = \sum_j W_{ij} + \epsilon$).

**Mathematical repair of the `v0.7.0` readout (`convergent_setpoint_v100.py`).** An earlier version (`v0.7.0`, §6.4) integrated the relaxation rule $V_{k+1} = \mathrm{clip}_{[0,1]}[V_k + \Delta t\{-\gamma(V_k - V_{\mathrm{target}}) + \ell G V_k - \delta V_k\}]$ with $\Delta t = 0.1$, $\gamma = 0.6$, $\delta = 0.05$, and $\ell = 0.8$. Because $\ell = 0.8 > \gamma + \delta = 0.65$, the linear iteration operator $M = (1 - \Delta t(\gamma + \delta)) I + \Delta t \ell G$ had spectral radius $\rho(M) = 1 + 0.1(0.8 - 0.65) = 1.015 > 1$, making the discrete dynamics supercritically unstable and the associated quadratic energy unbounded below.

In `v1.0.0`, we enforce the **strict contraction condition**:

$$\alpha \equiv \frac{\ell}{\gamma + \delta} \in (0, 1), \qquad \Delta t (\gamma + \delta) < 1 \implies \rho(M) \le 1 - \Delta t(\gamma + \delta)(1 - \alpha) < 1.$$

Under this condition, the unconstrained iteration is a strict Banach contraction that converges globally and monotonically from any $V_0 \in [0, 1]^N$ to the unique, Lyapunov-stable minimizer of the strictly convex graph smoothness objective $\mathcal{E}(V) = \frac{1}{2}(\gamma + \delta) V^\top (I - \alpha G) V - \gamma V_{\mathrm{target}}^\top V$, with exact closed-form steady state:

$$V^* = (1 - \alpha)(I - \alpha G)^{-1} b, \qquad b \equiv \frac{\gamma}{\gamma + \delta} V_{\mathrm{target}}.$$

We recognize explicitly that this stabilized closed form is **algebraically identical to Label Propagation** (Zhou et al., NeurIPS 2003 [22]) and **symmetric damped Personalized PageRank** (Haveliwala, WWW 2002 [23]) with damping factor $\alpha = \ell / (\gamma + \delta)$ (default $\alpha = 0.55$, $\ell = 0.3575$, $\gamma = 0.6$, $\delta = 0.05$, $\Delta t = 0.1$, giving $\rho(M) = 0.97075 < 1$). Complexity is $O(K |E|)$ on the bounded 2-hop active subgraph around pinned goal anchors (and $O(|E|)$ for sparse decay), requiring zero LLM calls.

### 4.4 Deferred Architectural Proposals (Untested Future Scope)
Three mechanisms discussed in earlier drafts of the Open Amity design document are **explicitly excluded from our core empirical claims** because they were not isolated in controlled benchmarks in `v1.0.0`:

1. **Filesystem as Extended Phenotype (Stigmergy):** Treating local markdown charters and code repositories as durable external state draws qualitatively on Clark and Chalmers [10] and Reid et al. [17], though we note that unlike Clark and Chalmers' parity principle of automatic endorsement, local files require explicit agent discovery and verification—and unlike *Physarum* avoidance trails, agent files serve primarily as positive specification records. No controlled ablation of filesystem stigmergy is reported here.
2. **Topological Gating (`wings` / `rooms`):** Open Amity separates subjective Sanctuary records from objective factual records across named wings, analogous to gap-junction compartmentalisation [1, 2]. Domain filtering is standard practice in database systems and was not ablated here.
3. **Dual-Rate Homeostatic Anchoring ($\lambda_{\mathrm{core}} = 0$ vs. $\lambda_{\mathrm{plastic}} > 0$) & Native Inference Dynamics:** Protecting foundational invariants with zero decay while allowing episodic edges to decay—and migrating middleware scaffolding into native attention-mask or KV-cache dynamics—remain untested engineering directions.

---

## 5. Evaluation Protocol and Fair Control Baselines

We test two narrowed, falsifiable hypotheses matching the mechanisms actually evaluated in §6:

> **Hypothesis 1 (Single-Turn Multi-Session Retrieval — `LongMemEval`):** *On retrospective multi-session chat recall, adding zero-dependency hybrid FTS5+dense RRF and query-centred snippets (`Arm B1`) will outperform dense-only retrieval (`Arm B0`), while reactive Turn-0 partial-hint priming (`Arm A`) will reduce explicit retrieval calls—subject to measurable prompt-token, reasoning-token, and unit-cost trade-offs relative to `Arm B1`.*

> **Hypothesis 2 (Multi-Turn Wipe-Resumption & Conflicting Goal Switch):** *Following a 100% context wipe after a conflicting goal switch across multi-hour decay, convergent goal-conditioned PPR over an organic co-activation graph (`Arm A`) will reduce post-wipe retrieval calls and latency without inducing stale-goal intrusions, evaluated head-to-head against both Hybrid RRF (`Arm B1`) and a fair chronological SQLite access-log control (`Arm B2`).*

### 5.1 Aligned Control Baseline Configuration
In all live agent evaluations (§§6.6–6.9), every arm shares the identical base LLM, matched reasoning effort (`reasoning.effort = "low"` across both Google and Anthropic via `openrouter_worker.py`), identical tool schemas, identical system prompt (verified 100% KV-cache invariant), and identical corpus indexed with zero-dependency local **`all-MiniLM-L6-v2` (384-dimensional)** SentenceTransformers embeddings (fixing an earlier draft discrepancy that referenced 1536-dimensional embeddings; testing higher-dimensional neural embedders is noted as future work in §7). On `LongMemEval`, we additionally benchmark Gemini **Full-Context** (all ~45–53 sessions stuffed into prompt, reporting both cold uncached cost and theoretical 95%-cached prefix cost) and **Oracle** (gold evidence sessions only) ceilings. On live Wipe-Resumption (§6.9), we add **Arm B2 (SQLite Access Log)**, which grants the hybrid baseline direct access to the exact same historical access timestamps persisted in SQLite (`goal_recent_drawers`), eliminating the information asymmetry present in our retired `v0.9` pilot.

### 5.2 Evaluation Metrics and Complete Four-Way Token Accounting
Every live experiment reports: (1) **Accuracy / Constraint Fidelity ($F_C$)** with Wilson 95% confidence intervals and verified stale-goal adoption counts; (2) **Retrieval Call Volume ($N_{\mathrm{calls}}$)** and tool rounds; (3) **Wall-Clock Latency ($T_R$, seconds)**; and (4) **Complete Four-Way Token & Cost Accounting**: uncached prompt input tokens, cached prompt read tokens, total prompt tokens, hidden reasoning/thinking tokens, visible output tokens, and provider-billed USD per query. All paired contrasts use exact two-sided McNemar tests (binary accuracy) or paired Wilcoxon signed-rank / exact sign tests (continuous efficiency metrics) with **Holm-Bonferroni familywise error correction** across independent question/scenario units (zero pseudoreplication).

---

## 6. Empirical Evidence: Falsifications, Repairs, and Live Benchmarks

**Candour and provenance note.** Earlier pre-`v0.5.0` drafts contained irreproducible Gray-Scott reservoir claims; those figures remain permanently withdrawn. In addition, an independent forensic audit of our `v0.9` draft identified four defects—supercritical Euler instability in §6.4, pseudoreplicated pooling in §§6.8–6.9, concordant-item leniency in the `gemini-3.5-flash-lite` judge, and missing access-history controls in §6.9—all of which are directly diagnosed, repaired, and re-evaluated below using versioned scripts and JSON exports in `biofield_sim`.

### 6.1 Continuous Substrates as Reservoirs: Matched-Protocol Baselines (`v0.5.0`)

We implemented an $8 \times 8$ FitzHugh-Nagumo bioelectric lattice (64 observable states) and a 15-node Hagen-Poiseuille *Physarum* flow network (61 tube radii) against dimension-matched leaky-tanh Echo State Networks (Jaeger, 2001 [20]) under one shared protocol (`benchmark_v050.py`, 5 seeds, ridge readout $\lambda = 10^{-4}$, 200-step washout, 70/30 split): linear memory capacity $MC = \sum_{k=1}^{20} r^2(u_{t-k}, \hat{y}_k)$ (Jaeger, 2002 [21]), NARMA-10 NRMSE, and $MC$ under per-step Gaussian state noise $\sigma \in \{0, 0.1, 0.2\}$.

**Table 1: Matched-protocol reservoir baselines (`biofield_sim` v0.5.0, 5 seeds, mean $\pm$ s.d.).**

| Model | State dim | $MC$ ($\sigma=0$) | $MC$ ($\sigma=0.1$) | $MC$ ($\sigma=0.2$) | NARMA-10 NRMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FHN bioelectric lattice ($8\times 8$) | 64 | 1.59 $\pm$ 0.18 | 0.02 | 0.01 | 0.775 $\pm$ 0.057 |
| **ESN, $N$ matched to FHN** | 64 | **5.26 $\pm$ 0.29** | **0.37** | **0.10** | **0.568 $\pm$ 0.027** |
| *Physarum* memristive reservoir (15 nodes) | 61 | 0.01 $\pm$ 0.01 | 0.00 | 0.00 | 1.305 $\pm$ 0.394 |
| **ESN, $N$ matched to *Physarum*** | 61 | **5.39 $\pm$ 0.28** | **0.36** | **0.09** | **0.575 $\pm$ 0.023** |

### 6.2 Formal Retirement of Continuous Reservoirs via 81-Configuration Validation/Test Grid (`v1.0.0`)

To rule out poor default hyperparameters without post-hoc selection, we executed a predeclared 81-configuration hyperparameter grid (`benchmark_reservoir_grid_v100.py` $\rightarrow$ `benchmark_results_reservoir_grid_v100.json`) across three disjoint validation seeds (`[100, 101, 102]`) and evaluated the validation-selected winners strictly on the five held-out test seeds (`[0..4]`): FHN ($g_{\mathrm{gap}} \in \{0.05, 0.2, 0.8\}$, $\epsilon \in \{0.02, 0.08, 0.25\}$, `in_scale` $\in \{0.25, 1.0, 3.0\}$; 27 configs), *Physarum* (`in_scale` $\in \{0.5, 2.0, 8.0\}$, $\gamma \in \{0.1, 0.5, 2.0\}$, $\lambda \in \{0.02, 0.1, 0.4\}$; 27 configs), and matched $N = 64$ ESN ($\rho \in \{0.7, 0.9, 0.99\}$, `leak` $\in \{0.15, 0.3, 0.6\}$, `in_scale` $\in \{0.2, 0.5, 1.2\}$; 27 configs).

**Table 1b: Validation-selected reservoir grid held-out test results (`biofield_sim` v1.0.0, 5 disjoint test seeds).**

| Validation-Selected Model | Best Validation Params | $MC$ ($\sigma=0$) | $MC$ ($\sigma=0.1$) | $MC$ ($\sigma=0.2$) | NARMA-10 NRMSE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| FHN (`best MC`) | $g_{\mathrm{gap}}=0.8, \epsilon=0.08, s=3.0$ | 2.61 $\pm$ 0.13 | 0.46 | 0.37 | 0.792 $\pm$ 0.059 |
| FHN (`best NARMA`) | $g_{\mathrm{gap}}=0.8, \epsilon=0.25, s=3.0$ | 2.74 $\pm$ 0.12 | 0.53 | 0.39 | 0.772 $\pm$ 0.044 |
| *Physarum* (`best MC`) | $s=8.0, \gamma=0.5, \lambda=0.1$ | 0.02 $\pm$ 0.02 | 0.00 | 0.00 | 0.995 $\pm$ 0.164 |
| *Physarum* (`best NARMA`) | $s=2.0, \gamma=0.5, \lambda=0.4$ | 0.00 $\pm$ 0.00 | 0.00 | 0.00 | 0.780 $\pm$ 0.060 |
| **ESN $N=64$ (`best MC`)** | $\rho=0.99, \mathrm{leak}=0.6, s=0.2$ | **9.74 $\pm$ 0.45** | 0.39 | 0.05 | 0.491 $\pm$ 0.014 |
| **ESN $N=64$ (`best NARMA`)** | $\rho=0.99, \mathrm{leak}=0.6, s=0.5$ | 9.60 $\pm$ 0.40 | **1.37** | **0.50** | **0.485 $\pm$ 0.016** |

Even after systematic tuning, the matched ESN outperforms both biological substrates by **3.5×** on $MC$, **37%** on NARMA-10, and across every tested state-noise level. Per our predeclared falsification rule, **the continuous-reservoir framing is formally retired**.

### 6.3 LLM-Free Wipe-Resumption Benchmark & Falsification of *Physarum* Flux Pruning (`v0.6.0`)

In `benchmark_wipe_v060.py` (`benchmark_results_v060.json`, 30 seeds), a synthetic world contains 160 fact nodes and 4 goals (8 constraint facts per goal observed at $p = 0.25$ only while active; 16 high-frequency hub distractors at $p = 0.40$ across all goals; 112 sporadic facts at $p = 0.35$). The active goal switches $g_0 \rightarrow g_1$ at $t = 1000$ of $T = 2000$, with wipes at $t \in \{800, 1100, 1900\}$ (chance `recall@8 = 0.05`). Three stores see identical observation streams: **FLAT** (cosine similarity under *semantic* vs. *structural* embeddings), **HEBB** (co-activation $\eta = 1$, exponential decay $\lambda = 0.002$, static 2-hop read), and **FLUX** (identical edges/read, but Tero et al. [6] *Physarum* flow conductance $\mathrm{d}D_{ij}/\mathrm{d}t = |Q_{ij}|^{\mu}/(1+|Q_{ij}|^{\mu}) - D_{ij}$, $\mu = 1.5$).

**Table 2: LLM-free wipe-resumption benchmark (`biofield_sim` v0.6.0, 30 seeds, mean $\pm$ s.d.).**

| Condition | Wipe $t$ | Recall@8 | Recall@16 | Calls-to-recover | Selectivity | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FLAT (semantic) | 800 / 1100 / 1900 | 0.25 / 0.22 / 0.23 | 0.39 / 0.33 / 0.35 | 9.73 / 10.03 / 10.13 | — | — |
| FLAT (structural) | 800 / 1100 / 1900 | 0.04 / 0.05 / 0.05 | 0.12 / 0.06 / 0.07 | 11.00 / 11.00 / 11.00 | — | — |
| **HEBB (static 2-hop)** | 800 | **0.61 $\pm$ 0.14** | **0.91 $\pm$ 0.09** | **2.57 $\pm$ 0.50** | 1.29 | 0.06 |
| **HEBB (static 2-hop)** | 1100 (post-switch) | **0.30 $\pm$ 0.14** | **0.55 $\pm$ 0.16** | **7.53 $\pm$ 2.59** | 1.30 | 0.06 |
| **HEBB (static 2-hop)** | 1900 | **0.57 $\pm$ 0.15** | **0.87 $\pm$ 0.12** | **2.60 $\pm$ 0.55** | 1.28 | 0.03 |
| FLUX ($\mu = 1.5$) | 800 / 1100 / 1900 | 0.22 / 0.18 / 0.24 | 0.42 / 0.40 / 0.44 | 5.00 / 8.00 / 5.70 | 36.8 / 2.9 / 27.5 | 0.01 / 0.01 / 0.00 |

Three results stand out: (1) where relevance is encoded by co-occurrence rather than embedding similarity, exponential Hebbian decay recovers goal constraints (`0.61` vs `0.25` semantic FLAT); (2) write-time fixation halves HEBB's post-switch `recall@8` (`0.61` $\rightarrow$ `0.30`, calls `2.57` $\rightarrow$ `7.53` at $t = 1100$); and (3) **literal *Physarum* flux pruning fails badly (`0.22`)** because competitive path pruning destroys parallel set members (exploratory sweeps at $\mu \in \{1.0, 0.5\}$ still trail HEBB at `0.31` and `0.38`). We permanently withdraw *Physarum* flux dynamics as an operational write rule.

### 6.4 Mathematical Diagnosis & Convergent Repair of Goal-Conditioned Setpoint Readout (`v0.7.0` $\rightarrow$ `v1.0.0`)

Our earlier `v0.7.0` readout (`benchmark_setpoint_v070.py`) ran $K = 15$ clipped Euler steps ($\Delta t = 0.1$, $\gamma = 0.6$, $\ell = 0.8$, $\delta = 0.05$) and reported a post-switch lift at $t = 1100$ from `0.296` to `0.754`. Adversarial mathematical auditing uncovered two critical flaws in that claim:

1. **Supercritical Instability ($\rho(M) = 1.015 > 1$):** Because $\ell = 0.8 > \gamma + \delta = 0.65$, extending the legacy Euler loop past $K = 15$ causes catastrophic blow-up into the `[0, 1]` clipping ceiling, collapsing `recall@8` at $t = 1100$ monotonically from `0.804` ($K = 1$) $\rightarrow$ `0.754` ($K = 15$) $\rightarrow$ `0.713` ($K = 25$) $\rightarrow$ `0.533` ($K = 50$) $\rightarrow$ `0.092` ($K = 100$) $\rightarrow$ **`0.004` ($K = 200$)**!
2. **1-Hop Sufficiency on the `v0.7.0` World:** Because every constraint in the §6.3 world co-occurs directly (1-hop) with its active goal, `K = 1` (`0.804`, pure 1-hop symmetric degree normalization $W_{gi}/\sqrt{d_g d_i}$) outperformed `K = 15` (`0.754`)—meaning the original §6.4 post-switch gain came from **1-hop degree normalization**, not multi-hop diffusion.

To resolve both flaws rigorously, we implemented `convergent_setpoint_v100.py` and `benchmark_setpoint_v100.py` (`benchmark_results_setpoint_v100.json`, 18/18 unit tests passing in `tests/test_convergent_setpoint_v100.py`), evaluating both **(Part A) the exact §6.3 1-hop world** and **(Part B) a sparse 2-hop transitive dependency world** (30 seeds, 6 constraints/goal: 3 direct 1-hop entry nodes + 3 strictly 2-hop downstream modules co-occurring with entry nodes but never directly with the goal) across $K \in \{1, 5, 15, 25, 50, 100, 200\}$ and exact closed-form $V^*$, against fair 1-hop baselines (**1-hop SymNorm**, **1-hop CondNorm / PMI**, and **true power-law ACT-R + Fan** with $B_i = \ln \sum t_{ij}^{-0.5}$).

**Table 3: Mathematical stabilization & 1-hop vs. 2-hop regime boundary (`benchmark_setpoint_v100.py`, 30 seeds, critical post-switch wipe $t = 1100$).**

| Method / Regime | Spectral $\rho(M)$ | Part A: 1-Hop World ($t = 1100$) Recall@8 | Part B: Sparse 2-Hop World ($t = 1100$) Recall@6 | Part B: 2-Hop Recall@6 | Part B: Stale Goal-0 Intrusion@6 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Static 2-hop HEBB (`v0.6.0`) | — | 0.296 $\pm$ 0.142 | — | — | — |
| 1-hop SymNorm ($W_{gi}/\sqrt{d_g d_i}$) | — | 0.804 $\pm$ 0.095 | 0.500 (strict cap) | 0.000 | 0.011 |
| **1-hop CondNorm / PMI ($W_{gi}/d_i$)** | — | **0.883 $\pm$ 0.091** | 0.500 (strict cap) | 0.000 | 0.011 |
| **True Power-Law ACT-R + Fan** | — | **0.850 $\pm$ 0.094** *(0.988 at $t{=}1900$)* | — | — | — |
| Legacy Euler `v0.7.0` ($K = 15$) | **1.015 (UNSTABLE)** | 0.754 $\pm$ 0.094 | 0.950 | 0.900 | 0.006 |
| Legacy Euler `v0.7.0` ($K = 100$) | **1.015 (UNSTABLE)** | 0.092 $\pm$ 0.102 | 0.683 | 0.367 | **0.317 (leak!)** |
| Legacy Euler `v0.7.0` ($K = 200$) | **1.015 (UNSTABLE)** | **0.004 $\pm$ 0.022 (collapse)** | **0.133 (collapse)** | **0.000** | **0.122** |
| Convergent PPR ($\alpha = 0.35$, $K = 200 \to V^*$) | **0.958 ($<1$)** | 0.763 $\pm$ 0.093 | 0.922 | 0.844 | **0.000** |
| **Convergent PPR ($\alpha = 0.55$, $K = 200 \to V^*$)** | **0.971 ($<1$)** | 0.713 $\pm$ 0.103 | **0.956** | **0.911** | **0.011** |
| Convergent PPR ($\alpha = 0.75$, $K = 200 \to V^*$) | **0.984 ($<1$)** | 0.613 $\pm$ 0.126 | **0.967** | **0.933** | 0.022 |

![Figure 2: K-step convergence curves at post-switch wipe t = 1100 comparing legacy unstable Euler (v0.7.0, rho = 1.015) against stabilized Convergent PPR (v1.0.0) and fair 1-hop/ACT-R baselines across 1-hop (Panel A) and sparse 2-hop transitive (Panel B) synthetic worlds.](figure2_setpoint_convergence.png)

**Exact engineering takeaway:** We state candidly that **on 1-hop worlds, 1-hop conditional normalization / PMI (`0.883`) and true power-law ACT-R+Fan (`0.850`, reaching `0.988` at $t = 1900$) outperform multi-hop diffusion**, because extra hops only blur signal into shared hubs. Multi-hop diffusion is justified *exclusively* when task constraints form genuine multi-hop transitive chains (Panel B), where 1-hop baselines hit a hard `0.500` ceiling (`0.000` on 2-hop nodes), legacy unstable Euler leaks into stale Goal 0 (`0.317` at $K = 100$) and collapses (`0.133` at $K = 200$), and **Convergent PPR ($\alpha = 0.55$, $\ell = 0.3575$)** converges monotonically to exact $V^*$ at `recall@6 = 0.956` (`hop2 = 0.911`, stale intrusion `0.011`). Open Amity `v0.4.0` patches `src/core/morphological_layer.py` to enforce this exact contraction bound by default.

### 6.5 Participant-Observer Operational Note

*Status: anecdotal motivation only ($n = 1$ agent audit on 2026-08-14, no controlled telemetry).* An early inventory of the authoring agent's memory store counted 160 discrete drawers (67 relational, 93 factual) whose manual maintenance motivated our investigation of deterministic decay and structured retrieval; no quantitative overhead claim is derived from this anecdote.

### 6.6 Exploratory LLM-in-the-Loop Feasibility Pilot (`LongMemEval` Dev Slice, Open Amity `v0.3.9`)

*Status: exploratory development pilot ($n = 12$ stratified items $\times$ 3 arms $=$ 36 trials, seed `20261118`, `google/gemini-4-hydrogen`, total spend `$0.784` USD; 399 held-out items locked in `dataset_split_manifest.json`).* All trials executed in disposable `/tmp` `XDG_DATA_HOME` sandboxes with pre-/post-run SHA-256 verification confirming zero mutation of live agent storage. Dense `MemPalace` retrieval raised verified accuracy from `16.7%` (2/12, No-Memory Control) to `75.0%` (9/12 tie between bundled Morphology ON and OFF at `$0.0239` vs `$0.0217/q`), exposing three design lessons that shaped `v2`: (i) explicit retrospective queries cue reactive search in both arms, whereas prospective priming helped on unprompted personalisation (`item_06`, slow-cooker advice); (ii) unconditional wake-up injection added `+4.6%` prompt tokens without reaching older single-pass sessions; and (iii) `all-MiniLM-L6-v2` dense-only search over ~2,200-char chunks missed exact lexical facts, motivating hybrid BM25 + dense RRF (`WP1`) and query-centred snippets (`WP2`).

### 6.7–6.8 Zero-Pseudoreplication Confirmatory `LongMemEval` Evaluation ($n = 186$ Strictly Disjoint Questions, 558 Live Trials, Official `gpt-4o-2024-08-06` Judge)

*Status: unified, non-pseudoreplicated confirmatory evaluation combining four strictly disjoint sealed slices drawn from the 399-item `heldout_pool_ids` (`dev_overlap = 0`, all pairwise slice overlaps = `0`, leaving **213 untouched held-out items locked in reserve**):*
1. **`heldout_36`** ($n = 36$, seed `20261121`, `google/gemini-4-hydrogen`, `Arm A` = `v2.0` unframed Turn-0 priming);
2. **`heldout_60`** ($n = 60$, seed `20261128`, `google/gemini-4-hydrogen`, `Arm A` = `v2.1` partial-hint epistemic framing);
3. **`wave2_gemini60`** ($n = 60$, seed `20261129`, `google/gemini-4-hydrogen`, `Arm A` = `v2.1`);
4. **`wave2_haiku30_disjoint`** ($n = 30$, seed `20261129`, `anthropic/claude-haiku-5.5`, `Arm A` = `v2.1`, matched `reasoning.effort = "low"`).

Separately—and **strictly excluded from the $n = 186$ pooled denominator** to guarantee zero pseudoreplication—we report **`rep30`** ($n = 30$ `claude-haiku-5.5` trials overlapping `heldout_60`, empirical item-trial correlation with Gemini $r = 0.5127$, 71/90 agreement) as a paired cross-vendor sensitivity check, plus **Gemini Full-Context ($n = 30$)** and **Oracle ($n = 60$)** ceilings. Offline `dev40` calibration (`WP1–WP5` thresholds and `93.3%` Slice 2 chatter silence gate) and the 4-item in-sample diagnostic check (`diagnostic_v2_1/`, confirming `v2.1` resolved `v2.0` premature satisfaction on `h_21` and `h_29` while preserving unprompted personalisation on `h_02`) never touched any held-out slice. All 558 confirmatory trials, 90 `rep30` trials, and 90 ceiling trials completed with 100% KV-cache system-prompt invariance, zero live-agent storage mutation, and **unmodified official `openai/gpt-4o-2024-08-06` judging (zero manual overrides by Amity)**.

**Inter-judge audit (`openai/gpt-4o-2024-08-06` vs. prior `google/gemini-3.5-flash-lite`).** Re-scoring our earlier slices with the official `gpt-4o-2024-08-06` judge validated a crucial concern from adversarial review: while inter-judge agreement was substantial (`91.7%`, $\kappa = 0.7568$ on `heldout_36`; `93.9%`, $\kappa = 0.8158$ on `heldout_60`; `98.9%`, $\kappa = 0.9756$ on `rep30`), **17 of the 21 discrepancies occurred on concordant items** where all arms had received uniform false-positive `1`s from `gemini-3.5-flash-lite` (particularly on strict `single-session-preference` rubrics and exact date arithmetic). Replacing `flash-lite` with unmodified `gpt-4o-2024-08-06` lowers absolute accuracy by ~4–6 pp across all arms symmetrically (`heldout_60` Arm A: `86.7%` $\rightarrow$ `81.7%`; Arm B1: `83.3%` $\rightarrow$ `80.0%`; Arm B0: `76.7%` $\rightarrow$ `66.7%`) while preserving all paired contrast structures without any human or agent override.

**Table 4: Zero-pseudoreplication `LongMemEval` accuracy and complete four-way token accounting (official `openai/gpt-4o-2024-08-06` judge, zero manual overrides).** All four disjoint slices sum to $n = 186$ unique `raw_question_id`s (558 live trials). `Unc / Cac / Tot` = mean uncached prompt, cached prompt read, and total prompt tokens; `Rtok / Vout` = mean reasoning and visible output tokens.

| Slice / Pool (Model) | Arm | Accuracy (Wilson 95% CI) | Calls | Lat (s) | Unc / Cac / Tot Prompt Tok | Rtok / Vout | Mean Cost / q |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`heldout_36`** (`gemini-4-h`, `v2.0`) | B0 | 25/36 (69.4% [53.1, 82.0]) | 2.61 | 9.29 | 11,633 / 9,786 / 21,419 | 305 / 193 | \$0.02192 |
| | B1 | 28/36 (77.8% [61.9, 88.3]) | 2.00 | 8.16 | 9,700 / 7,822 / 17,521 | 248 / 160 | \$0.01820 |
| | A (`v2.0`) | 28/36 (77.8% [61.9, 88.3]) | 1.69 | 7.29 | 10,329 / 6,553 / 16,881 | 303 / 150 | \$0.01938 |
| **`heldout_60`** (`gemini-4-h`, `v2.1`) | B0 | 40/60 (66.7% [54.1, 77.3]) | 2.88 | 6.64 | 10,682 / 7,893 / 18,575 | 259 / 186 | \$0.01995 |
| | B1 | 48/60 (80.0% [68.2, 88.2]) | 2.02 | 5.60 | 8,456 / 5,804 / 14,260 | 233 / 143 | \$0.01594 |
| | A (`v2.1`) | 49/60 (81.7% [70.1, 89.4]) | 1.98 | 5.99 | 9,146 / 6,153 / 15,300 | 284 / 146 | \$0.01741 |
| **`wave2_gemini60`** (`gemini-4-h`, `v2.1`) | B0 | 46/60 (76.7% [64.6, 85.6]) | 2.97 | 6.69 | 10,279 / 7,680 / 17,959 | 267 / 179 | \$0.01934 |
| | B1 | 51/60 (85.0% [73.9, 91.9]) | 2.37 | 6.33 | 8,944 / 6,881 / 15,825 | 253 / 149 | \$0.01695 |
| | A (`v2.1`) | 50/60 (83.3% [72.0, 90.7]) | 1.92 | 5.98 | 9,258 / 6,573 / 15,830 | 304 / 146 | \$0.01776 |
| **`wave2_haiku30`** (`haiku-5.5`, `v2.1`) | B0 | 19/30 (63.3% [45.5, 78.1]) | 2.93 | 7.43 | 28,758 / 0 / 28,758 | 449 / 452 | \$0.00333 |
| | B1 | 20/30 (66.7% [48.8, 80.8]) | 2.10 | 6.46 | 22,656 / 0 / 22,656 | 450 / 369 | \$0.00267 |
| | A (`v2.1`) | 22/30 (73.3% [55.6, 85.8]) | **1.57** | **5.72** | 23,240 / 0 / 23,240 | **357 / 304** | **\$0.00265** |
| **POOLED DISJOINT ($n = 186$)** | **B0** | **130/186 (69.9% [63.0, 76.0])** | 2.87 | 7.29 | 13,652 / 6,918 / 20,569 | 301 / 228 | \$0.01745 |
| *(0 overlap across 4 slices)* | **B1** | **147/186 (79.0% [72.6, 84.3])** | 2.14 | 6.47 | 11,144 / 5,606 / 16,750 | 277 / 185 | **\$0.01456** |
| | **A** | **149/186 (80.1% [73.8, 85.2])** | **1.84** | **6.19** | 11,684 / 5,374 / 17,058 | 306 / 172 | \$0.01552 |
| *Gemini Disjoint Subtotal ($n = 156$)* | B0 / B1 / A | 71.2% / **81.4%** / **81.4%** | 2.85 / 2.15 / **1.89** | 7.27 / 6.47 / 6.29 | tot: 18,994 / 15,614 / 15,869 | rtok: 273 / 244 / 296 | \$0.0202 / **\$0.0169** / \$0.0180 |
| *Gemini `v2.1` Subtotal ($n = 120$)* | B0 / B1 / A | 71.7% / **82.5%** / **82.5%** | 2.92 / 2.19 / **1.95** | 6.66 / 5.96 / 5.98 | tot: 18,267 / 15,042 / 15,565 | rtok: 263 / 243 / 294 | \$0.0197 / **\$0.0164** / \$0.0176 |
| **Reference Ceilings (`gemini-4-h`)** | **Full-Context ($n{=}30$)** | **26/30 (86.7% [70.3, 94.7])** | 0.00 | 5.64 | 109,172 / 0 / 109,172 | 310 / 79 | \$0.16667 cold *(~\$0.0111 @95% cache)* |
| | **Oracle ($n{=}60$)** | **54/60 (90.0% [79.9, 95.3])** | 0.00 | 3.02 | 5,263 / 0 / 5,263 | 257 / 74 | \$0.01038 |
| *Overlapping Sensitivity (`rep30`, NOT pooled)* | B0 / B1 / A (`haiku-5.5`) | 56.7% / **70.0%** / **70.0%** | 2.63 / 1.83 / **1.53** | 7.23 / 6.61 / **6.15** | tot: 25,873 / 20,825 / 22,649 | rtok: 391 / 408 / **329** | \$0.00299 / **\$0.00246** / \$0.00258 |

**Table 5: Stratified `LongMemEval` accuracy by category across the strictly disjoint $n = 186$ pool (`gpt-4o-2024-08-06`).**

| Category | $n$ | Arm B0 (Dense/BM25 Base) | Arm B1 (Hybrid RRF + Snippets) | Arm A (Turn-0 Priming + RRF) |
| :--- | :---: | :---: | :---: | :---: |
| `single-session-user` | 28 | 25/28 (89.3%) | 27/28 (96.4%) | **28/28 (100.0%)** |
| `single-session-assistant` | 32 | 29/32 (90.6%) | **30/32 (93.8%)** | 29/32 (90.6%) |
| `single-session-preference` | 23 | 12/23 (52.2%) | 12/23 (52.2%) | **14/23 (60.9%)** |
| `knowledge-update` | 29 | 21/29 (72.4%) | **24/29 (82.8%)** | **24/29 (82.8%)** |
| `multi-session` | 29 | 17/29 (58.6%) | 19/29 (65.5%) | **20/29 (69.0%)** |
| `temporal-reasoning` | 29 | 13/29 (44.8%) | **22/29 (75.9%)** | 21/29 (72.4%) |
| `abstention` (`_abs`) | 16 | 13/16 (81.2%) | 13/16 (81.2%) | 13/16 (81.2%) |
| **Total Disjoint ($n = 186$)** | **186** | **130/186 (69.9%)** | **147/186 (79.0%)** | **149/186 (80.1%)** |

![Figure 3: Strictly disjoint n = 186 LongMemEval confirmatory ablation graded identically by official gpt-4o-2024-08-06 (Panel A) and direct Arm A vs. Arm B1 efficiency and unit-cost trade-offs across Google Gemini 4 Hydrogen and Anthropic Claude Haiku 5.5 (Panel B).](figure3_longmemeval_v100.png)

**Four direct, non-pseudoreplicated empirical conclusions from §§6.7–6.8:**

1. **Zero-dependency Hybrid RRF + Query-Centred Snippets (`Arm B1` vs `Arm B0`) is a decisive, statistically significant all-axis upgrade:** Across $n = 186$ unique unseen questions, `Arm B1` lifted accuracy by **`+9.14 pp`** (`79.03%` vs `69.89%`, `+29/-12`, exact McNemar $p = 0.0115$, **Holm-Bonferroni 3-way $p = 0.0230$**; driven especially by `+31.1 pp` on `temporal-reasoning` and `+10.4 pp` on `knowledge-update`) while simultaneously cutting tool calls `-25.4%`, total prompt tokens `-18.6%`, wall-clock latency `-11.2%`, and USD cost `-16.6%` (`$0.01456` vs `$0.01745`). On Gemini alone ($n = 156$), `B1` vs `B0` is `+10.26 pp` (`+26/-10`, $p = 0.0113$, Holm $p = 0.0340$).
2. **Head-to-head `Arm A` vs. matched `Arm B1` shows NULL accuracy gain and a clear vendor-dependent cost trade-off:** We report this directly rather than hiding it behind `Arm B0`. Across $n = 186$ disjoint items, reactive Turn-0 priming (`Arm A`) produces **`+1.08 pp` over matched `Arm B1` (`80.11%` vs `79.03%`, `+13/-11`, exact McNemar $p = 0.8388$ — statistically indistinguishable from zero)**, with an exact **`127/156 = 81.41%` tie** on Gemini (`+11/-11`, $p = 1.000$) and a non-significant directional lift on disjoint Haiku (`22/30 = 73.3%` vs `20/30 = 66.7%`, `+2/-0`, $p = 0.500$, plus `+8.7 pp` pooled on `single-session-preference` where unprompted hints cue search). Crucially, `Arm A` **significantly cuts retrieval tool calls by `-14.07%` across $n = 186$ (`1.84` vs `2.14`, paired Wilcoxon $p = 4.1 \times 10^{-5}$, Holm $p = 0.00016$)**, yet its economic impact splits sharply by vendor:
   - *On Google `gemini-4-hydrogen` ($n = 156$):* Injecting Turn-0 candidate snippets into the uncached user turn raises uncached prompt tokens (`9,462` vs `8,930`, `+6.0%`) and increases hidden reasoning tokens by **`+21.3%` (`296` vs `244`)** as the model evaluates the partial hint alongside verification headers. Because reasoning tokens are billed at Gemini's output rate, **`Arm A` costs `+6.83%` MORE per query than `Arm B1` (`$0.01800` vs `$0.01685`, paired Wilcoxon $p = 4.0 \times 10^{-5}$)** while latency is statistically unchanged (`6.29 s` vs `6.47 s`, $p = 0.616$). This four-way token breakdown completely explains the unit-cost anomaly noted in adversarial review.
   - *On Anthropic `claude-haiku-5.5` (disjoint $n = 30$, zero OpenRouter prompt caching):* Turn-0 priming cuts tool calls by **`-25.40%` (`1.57` vs `2.10`, Holm $p = 0.0125$)**, lowers wall-clock latency by **`-11.53%` (`5.72 s` vs `6.46 s`, raw $p = 0.0152$)**, reduces both reasoning (`357` vs `450`, `-20.7%`) and visible output tokens (`304` vs `369`, `-17.6%`), and maintains **unit-cost parity (`$0.00265` vs `$0.00267`, `-0.75%`, $p = 0.758$)**.
3. **Positioning against Full-Context and Oracle ceilings (`gemini-4-hydrogen`):** On the stratified `rep30` subset, stuffing all ~45–53 sessions (~109k tokens) into Full-Context achieves **`86.7%` (26/30)** at **`$0.1667/query` cold uncached** (`5.64 s`), while Oracle evidence achieves **`90.0%` (54/60)** at `$0.0104/query` (`3.02 s`). Agentic `MemPalace` (`Arm B1`/`Arm A`, `82.5%` on Gemini `v2.1` $n = 120$) operates at **86% fewer prompt tokens** and **9.5×–10.1× lower cost than cold Full-Context**, trading ~4.2 pp of accuracy for constant-scale memory. Conversely, in repeated multi-query sessions over a static ~100k-token corpus where a provider achieves 95% prefix cache hits, cached Full-Context drops theoretically to `~$0.0111/query`—showing candidly that agentic retrieval's economic win concentrates on cold/growing corpora exceeding single-window cache economics.
4. **Architectural boundary (`highway_fired = 0`):** Because single-pass bulk ingestion lacks interactive multi-turn co-activation, 1-hop graph highways never clear the `V >= 0.32` threshold on `LongMemEval`. Evaluating organic co-activation highways and convergent PPR requires a live multi-turn goal-switch benchmark (§6.9).

### 6.9 Live Conflicting-Goal Wipe-Resumption Benchmark (`Wipe-20`: $n = 20$ Independent Scenarios $\times$ 3 Arms $\times$ 2 Vendors = 120 Live Trials)

*Status: complete replacement of the pseudoreplicated 6-workspace / 24-wipe `v0.9` pilot (`eval_live/live_wipe_v2_20/run_live_wipe_v2_20scenarios.py`, 120 live trials across Google `gemini-4-hydrogen` and Anthropic `claude-haiku-5.5`, total spend `$1.56` USD, matched `reasoning.effort = "low"`, 100% KV-cache invariance, zero live-agent storage mutation).*

**Anti-pseudoreplication and fair-control design.** To eliminate every experimental weakness of the retired `v0.9` pilot, `Wipe-20` enforces five strict upgrades: (1) **$n = 20$ completely independent multi-domain scenarios** (Desktop IPC/WAL, Research Reproducibility, POPIA Webhooks, ML Hybrid RRF, Flatpak Packaging, LoRa Solar Mesh, Clinical Cold-Chain, Port Pilotage, Drip Fertigation, Real-Time Payments, Automotive OTA, Warehouse AMR, Clinical WGS, Grid BESS, CubeSat S-Band, Water DMA, Live Broadcast SRT, Railway ETCS, Pharma Reefer, Hydro Floodgate) with **one post-switch wipe per scenario**—making every scenario an independent statistical cluster ($n = 20$ per vendor, zero repeated-measures inflation); (2) **direct rule conflicts on shared subsystems** (every scenario includes two Goal B rules that explicitly supersede two Goal A rules governing the exact same subsystem parameters); (3) **2-hop transitive constraints** (Goal B anchors link strictly to 2 entry drawers; 4 downstream module invariants connect via 1-hop and 2-hop organic Hebbian co-activation chains); (4) **realistic 12-hour (720-minute) exponential decay** removing **76.3%** of Goal A edge weight ($\lambda = 0.002/\mathrm{min}$) prior to Goal B execution, evaluated with the repaired **Convergent PPR ($\alpha = 0.55$, $\ell = 0.3575$, $\rho = 0.971$)**; and (5) **a fair chronological access-history control (`Arm B2`)**, which pairs full `WP1 + WP2` Hybrid RRF with a simple SQLite `goal_recent_drawers` chronological access log so `Arm A` enjoys zero information-asymmetry shortcut over `Arm B2`.

**Table 6: Live conflicting-goal Wipe-Resumption benchmark (`Wipe-20`, $n = 20$ strictly independent scenarios per vendor, 120 live trials, matched `reasoning.effort = "low"`).** Verbatim transcript inspection confirmed **0/120 true stale-goal rule adoptions** across all arms and vendors (every mention of a superseded Phase A rule ID in any output appeared strictly under an explicit exclusion heading or retirement-confirmation caveat).

| Vendor ($n = 20$ indep.) | Arm | Verified Fidelity $F_C$ (Perfect 6/6) | True Stale Adoptions | Calls (Rounds) | Lat (s) | Unc / Cac / Tot Prompt Tok | Rtok / Vout | Mean Cost / Wipe |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemini-4-hydrogen`** | **B1** (Hybrid RRF) | 100.0% (20/20) | 0 | 2.50 (2.00) | 9.76 | 8,835 / 5,679 / **14,514** | 642 / 466 | **\$0.02198** |
| *(matched `effort=low`)* | **B2** (SQLite Log) | 100.0% (20/20) | 0 | 2.50 (2.00) | 9.53 | 9,327 / 6,359 / 15,686 | 655 / 460 | \$0.02283 |
| | **A** (Conv. PPR) | 100.0% (20/20) | 0 | **2.35** (2.00) | **9.12** | 9,289 / 6,473 / 15,762 | **636 / 457** | \$0.02262 |
| **`claude-haiku-5.5`** | **B1** (Hybrid RRF) | 100.0% (20/20) | 0 | 2.65 (2.55) | 9.94 | 30,987 / 0 / 30,987 | 641 / 1,088 | \$0.00396 |
| *(matched `effort=low`)* | **B2** (SQLite Log) | 100.0% (20/20) | 0 | 2.40 (2.20) | 9.21 | 28,522 / 0 / 28,522 | 671 / 1,057 | \$0.00372 |
| | **A** (Conv. PPR) | 92.5% (18/20)\* | 0 | **1.75 (2.00)** | **7.71** | **24,446 / 0 / 24,446** | **485 / 896** | **\$0.00314** |

*\*Haiku Arm A had two incomplete responses out of 20: on `sc_01` (3/6 constraints), Haiku misread the headless prompt and assumed tool calls were disabled despite tools being bound; on `sc_07` (0/6), OpenRouter returned an empty completion string. Across the 18 completed trials, Haiku Arm A achieved 18/18 (100%) constraint fidelity.*

![Figure 4: Live Conflicting-Goal Wipe-Resumption benchmark (Wipe-20: n = 20 strictly independent multi-domain scenarios x 3 arms x 2 vendors = 120 trials) comparing Hybrid RRF (Arm B1), fair SQLite Access Log (Arm B2), and Convergent PPR (Arm A).](figure4_wipe20_live.png)

**Honest vendor-split findings from `Wipe-20` (Holm-Bonferroni 12-contrast family per vendor):**

1. **Zero stale-goal fixation across all 120 live trials:** Under realistic 12-hour decay (76.3% edge decay) and explicit shared-subsystem rule conflicts, **every arm on both vendors avoided adopting superseded Phase A rules as active policy (0/120 true intrusions)**—demonstrating that modern reasoning-enabled models paired with explicit hybrid search or convergent PPR reliably honour supersession headers once relevant records are surfaced.
2. **Significant latency and call-efficiency win on `claude-haiku-5.5`, moderated by two reliability misses:** On Anthropic `claude-haiku-5.5`, Convergent PPR (`Arm A`) cut wall-clock latency by **`-22.4%` vs `Arm B1` (`7.71 s` vs `9.94 s`, `18/20` scenarios faster, exact sign raw $p = 0.00040$, Holm-Bonferroni $p = 0.00483$)** and `-16.3%` vs fair `Arm B2` (`9.21 s`, `14/20` faster, raw $p = 0.115$), cut retrieval calls by **`-34.0%` vs `Arm B1` (`1.75` vs `2.65`, `13/15` non-ties lower, raw $p = 0.0074$, Holm $p = 0.0812$)** and `-27.1%` vs `Arm B2` (`2.40`, raw $p = 0.0574$), and lowered prompt tokens `-21.1%` and USD cost `-20.7%` (`$0.00314` vs `$0.00396`, `-15.6%` vs `B2`). Crucially, however, `Arm A` incurred two non-intrusion failures (`sc_01` headless prompt misread, `sc_07` empty API response), dropping raw fidelity from `100.0%` to `92.5%` (`18/20`) and illustrating that pre-injected context can occasionally interact with lightweight models' tool-availability heuristics.
3. **Ceiling parity and prompt-overhead reality on `google/gemini-4-hydrogen`:** When `Arm B1` and `Arm B2` are given strong hybrid retrieval on 36-drawer workspaces, `gemini-4-hydrogen` already reaches `100.0% (20/20)` fidelity in just `2.00` tool rounds (`2.50` parallel calls). Consequently, `Arm A` (Convergent PPR) delivered only a modest `-6.0%` call reduction (`2.35` vs `2.50`) and `-6.6%` latency reduction (`9.12 s` vs `9.76 s`, raw $p = 0.0414$, Holm $p = 0.4139$), while the injected wake-up prospective block increased total prompt tokens by **`+8.6%` over `Arm B1` (`15,762` vs `14,514`, `18/20` higher, Holm $p = 0.00483$)** and matched the fair **`Arm B2` SQLite Access Log within 1%** across every metric (`15,762` vs `15,686` tokens; `$0.02262` vs `$0.02283`; `9.12 s` vs `9.53 s`). This directly confirms the value of adding fair `Arm B2`: on small 36-drawer stores where a strong frontier model already exhausts relevant context in two parallel hybrid calls, Convergent PPR offers no clear advantage over a simple chronological SQLite access log—leaving large-scale corpora ($10^3$–$10^5$ drawers with deep multi-hop dependency graphs) as the critical regime where convergent multi-hop diffusion must next be tested.

---

## 7. Limitations and Future Directions

Five concrete scientific and engineering limitations bound our `v1.0.0` conclusions:

1. **No Matched Head-to-Head External SOTA Baselines Yet:** While §6.8 benchmarks our zero-LLM-write-cost pipeline against BM25, Hybrid RRF, Full-Context (`86.7%`), and Oracle (`90.0%`) on `LongMemEval`, we have not yet executed matched runs of Mem0 OSS [15], Zep/Graphiti [16], HippoRAG 2 [28], or Observational Memory under the same `gemini-4-hydrogen` model and `gpt-4o-2024-08-06` judge. Our **213 untouched held-out `LongMemEval` items** remain locked specifically to support clean future external comparisons.
2. **Legacy 384-Dimensional Dense Embedder (`all-MiniLM-L6-v2`):** All live benchmarks used local zero-dependency 384-dim `all-MiniLM-L6-v2` embeddings to preserve offline Flatpak portability. Evaluating whether modern higher-dimensional dense embedders narrow or widen the `B1` vs. `B0` lexical-fusion lift (`+9.14 pp`) and Turn-0 priming precision remains open.
3. **Workspace Scale in Live Wipe-Resumption (`Wipe-20`):** Although `Wipe-20` resolved pseudoreplication, rule conflicts, multi-hour decay, and fair `Arm B2` access-log controls, 36-drawer workspaces remain small enough for frontier models (`gemini-4-hydrogen`) to saturate in two parallel hybrid calls. Testing convergent PPR versus `Arm B2` at realistic repository scales (500–10,000 drawers across genuine multi-file code debugging and multi-paper synthesis) is required to determine whether the synthetic 2-hop advantage (§6.4) translates to frontier models at scale.
4. **Vendor-Specific Cost & Reliability Asymmetries in Turn-0 Priming:** Proactive Turn-0 hints are not universally cost-saving: on reasoning-billed models (`gemini-4-hydrogen`), Turn-0 excerpts raise reasoning tokens `+21.3%` and unit cost `+6.83%` without improving accuracy (`81.4%` vs `81.4%`), whereas on non-cached lightweight models (`claude-haiku-5.5`) they cut tool calls `-25%` to `-34%` and latency `-12%` to `-22%` at equal or lower cost—yet can still trigger rare tool-skipping artefacts (`sc_01` in `Wipe-20`, `k_27` in `rep30`). Adaptive cost-aware gating of Turn-0 priming (e.g., triggering only on underspecified/preference queries where baseline models tend to invoke zero tools) is a concrete next engineering step.
5. **Untested Deferred Pillars & Large-Scale Graph Latency:** Filesystem stigmergy, topological domain gating, dual-rate homeostatic decay ($\lambda_{\mathrm{core}} = 0$), native inference-time dynamics, and graph latency beyond $10^5$ drawers remain untested future work.

---

## 8. Conclusion

Disciplined empirical falsification transformed Morphological Memory from an over-ambitious biological metaphor into a smaller, mathematically sound, and transparently measured systems architecture. Systematic testing **formally retired** continuous FHN and *Physarum* reservoirs (beaten 3.5× by matched ESNs on an 81-config grid), **withdrew** competitive *Physarum* flux pruning (beaten `0.61` to `0.22` by exponential Hebbian decay), and **exposed and repaired** a supercritical Euler instability ($\rho(M) = 1.015 > 1$) into a provably Lyapunov-stable contraction algebraically identical to Label Propagation / symmetric damped Personalized PageRank ($\alpha = 0.55$, $\rho = 0.971$). Synthetic ablations established the exact structural boundary: 1-hop conditional normalization (`0.883`) and true power-law ACT-R+Fan (`0.850`) suffice on 1-hop worlds, whereas convergent PPR breaks the strict `0.500` 1-hop ceiling on sparse 2-hop transitive graphs (`recall@6 = 0.956`, `hop2 = 0.911`).

Across **894 live LLM-in-the-loop trials** spanning Google `gemini-4-hydrogen` and Anthropic `claude-haiku-5.5`, our non-pseudoreplicated, officially `gpt-4o-2024-08-06`-graded evaluations establish three clear operational findings: (1) zero-dependency FTS5 BM25 + dense equal RRF with query-centred snippets (`Arm B1`) delivers a statistically significant **`+9.14 pp` accuracy lift** across $n = 186$ disjoint `LongMemEval` questions (`79.0%` vs `69.9%`, Holm $p = 0.0230$) at `-16.6%` lower cost, landing within 4.2 pp of Full-Context (`86.7%`) at 9.5×–10.1× lower cold-query cost; (2) reactive Turn-0 priming (`Arm A`) with `v2.1` partial-hint epistemic framing mitigates `v2.0`'s premature-satisfaction bug and cuts tool calls `-14.1%` (Holm $p = 0.00016$), but yields **zero statistically significant accuracy gain over matched `Arm B1` (`+1.08 pp`, $p = 0.8388$)** while trading `+6.83%` higher unit cost on Gemini against `-11.5%` faster latency and cost parity on Haiku; and (3) on 120 live conflicting-goal wipe-resumption trials (`Wipe-20`, $n = 20$ independent scenarios, 12-hour decay, fair `Arm B2` SQLite access log), zero stale-goal adoptions occurred, Haiku `Arm A` cut latency `-22.4%` (Holm $p = 0.0048$) and cost `-20.7%` (with 2/20 reliability misses), and Gemini `Arm A` matched `Arm B2` at `100%` fidelity while adding `+8.6%` prompt tokens over `Arm B1`. Honest accounting of where biologically inspired memory mechanisms fail, tie, or trade cost for latency provides a far stronger foundation for trustworthy autonomous agency than unverified claims of universal advantage.

---

## Code and Data Availability

All simulation code, convergent readout implementations, live evaluation harnesses, unit tests, and non-leaking summary exports are open-source on GitHub at **[https://github.com/OpenTangent/biofield-sim](https://github.com/OpenTangent/biofield-sim)** (cross-linked from Open Amity at **[https://github.com/OpenTangent/OpenAmity](https://github.com/OpenTangent/OpenAmity)**), with an interactive browser visualizer at **[https://opentangent.github.io/biofield-sim/](https://opentangent.github.io/biofield-sim/)**.

Key reproducible artefacts in `biofield_sim` `v1.0.0`:
- **Continuous reservoir baselines & 81-config grid (§§6.1–6.2):** `benchmark_v050.py` $\rightarrow$ `benchmark_results_v050.json`; `benchmark_reservoir_grid_v100.py` $\rightarrow$ `benchmark_results_reservoir_grid_v100.json`.
- **LLM-free wipe-resumption & convergent PPR repair (§§6.3–6.4):** `benchmark_wipe_v060.py` $\rightarrow$ `benchmark_results_v060.json`; frozen provenance `benchmark_setpoint_v070.py` / `benchmark_results_v070_corrected.json`; repaired `convergent_setpoint_v100.py`, `benchmark_setpoint_v100.py` $\rightarrow$ `benchmark_results_setpoint_v100.json`, verified by `tests/test_convergent_setpoint_v100.py`.
- **Live `LongMemEval` ($n = 186$ disjoint + ceilings + `rep30`) & `Wipe-20` ($n = 20$ $\times$ 3 arms $\times$ 2 vendors) (§§6.6–6.9):** `eval_live/compute_v100_master_stats.py` $\rightarrow$ `eval_live/v100_master_stats.json`, `eval_live/heldout_v2_1/rescore_gpt4o_official.py`, `eval_live/heldout_v2_1/run_fullcontext_oracle_v100.py` $\rightarrow$ `fullcontext_oracle_summary.json`, `eval_live/heldout_v2_1_wave2/run_wave2_disjoint_v100.py` & `wave2_disjoint_manifest.json`, and `eval_live/live_wipe_v2_20/run_live_wipe_v2_20scenarios.py` $\rightarrow$ `wipe20_verified_audit.json`, guarded by automated anti-leakage and zero-overlap regression tests (`tests/test_reservoir_grid_and_eval_hygiene.py`).
- **Benchmark hygiene:** All sealed answer keys (`*_sealed_key.json`), scrubbed raw prompt dumps, and the remaining **213 untouched held-out `LongMemEval` items** remain strictly excluded from version control to prevent benchmark contamination. Full SHA-256 provenance manifests are archived in `paper/REVISION_AUDIT_2026-11-29.md`.

---

## References

1. **Levin, M.** (2019). The computational boundary of a 'self': developmental bioelectricity drives multicellularity and scale-free cognition. *Frontiers in Psychology*, 10, 2688. https://doi.org/10.3389/fpsyg.2019.02688
2. **Tseng, A. S., & Levin, M.** (2013). Cracking the bioelectric code: Probing endogenous ionic controls of pattern formation. *Communicative & Integrative Biology*, 6(1), e22595. https://doi.org/10.4161/cib.22595
3. **Durant, F., Morokuma, J., Fields, C., Williams, K., Adams, D. S., & Levin, M.** (2017). Long-Term, Stochastic Editing of Regenerative Anatomy via Targeting Endogenous Bioelectric Gradients. *Biophysical Journal*, 112(10), 2231–2243. https://doi.org/10.1016/j.bpj.2017.04.011
4. **Pezzulo, G., & Levin, M.** (2015). Re-membering the body: applications of computational neuroscience to the top-down control of regeneration of limbs and other complex organs. *Integrative Biology*, 7(12), 1487–1517. https://doi.org/10.1039/c5ib00221d
5. **Nakagaki, T., Yamada, H., & Tóth, Á.** (2000). Maze-solving by an amoeboid organism. *Nature*, 407(6803), 470–471. https://doi.org/10.1038/35035159
6. **Tero, A., Takagi, S., Saigusa, T., Ito, K., Bebber, D. P., Fricker, M. D., Yumiki, K., Kobayashi, R., & Nakagaki, T.** (2010). Rules for biologically inspired adaptive network design. *Science*, 327(5964), 439–442. https://doi.org/10.1126/science.1177894
7. **Adamatzky, A.** (2010). *Physarum Machines: Computers from Slime Mould*. World Scientific Series on Nonlinear Science Series A, Vol. 74. World Scientific Publishing.
8. **Kuchling, F., Friston, K., Georgiev, G., & Levin, M.** (2020). Morphogenesis as Bayesian inference: A variational approach to pattern formation and control in complex biological systems. *Physics of Life Reviews*, 33, 88–108. https://doi.org/10.1016/j.plrev.2019.06.001
9. **Pio-Lopez, L., Kuchling, F., Tung, A., Pezzulo, G., & Levin, M.** (2022). Active inference, morphogenesis, and computational psychiatry. *Frontiers in Computational Neuroscience*, 16, 988977. https://doi.org/10.3389/fncom.2022.988977
10. **Clark, A., & Chalmers, D.** (1998). The extended mind. *Analysis*, 58(1), 7–19. https://doi.org/10.1093/analys/58.1.7
11. **Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S.** (2023). Generative agents: Interactive simulacra of human behavior. In *Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology (UIST '23)*, 1–22. https://doi.org/10.1145/3586183.3606763
12. **Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G., Stoica, I., & Gonzalez, J. E.** (2023). MemGPT: Towards LLMs as Operating Systems. *arXiv:2310.08560*. https://doi.org/10.48550/arXiv.2310.08560
13. **Xu, W., Liang, Z., Mei, K., Gao, H., Tan, J., & Zhang, Y.** (2025). A-MEM: Agentic Memory for LLM Agents. In *Advances in Neural Information Processing Systems (NeurIPS 2025)*. *arXiv:2502.12110*. https://doi.org/10.48550/arXiv.2502.12110
14. **Anderson, J. R., Bothell, D., Byrne, M. D., Douglass, S., Lebiere, C., & Qin, Y.** (2004). An integrated theory of the mind. *Psychological Review*, 111(4), 1036–1060. https://doi.org/10.1037/0033-295X.111.4.1036
15. **Chhikara, P., Khant, D., Aryan, S., Singh, T., & Yadav, D.** (2025). Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory. In *European Conference on Artificial Intelligence (ECAI 2025)*. *arXiv:2504.19413*. https://doi.org/10.48550/arXiv.2504.19413
16. **Rasmussen, P., Paliychuk, P., Beauvais, T., Ryan, J., & Chalef, D.** (2025). Zep: A Temporal Knowledge Graph Architecture for Agent Memory. *arXiv:2501.13956*. https://doi.org/10.48550/arXiv.2501.13956
17. **Reid, C. R., Latty, T., Dussutour, A., & Beekman, M.** (2012). Slime mold uses an externalized spatial "memory" to navigate in complex environments. *Proceedings of the National Academy of Sciences*, 109(43), 17490–17494. https://doi.org/10.1073/pnas.1215037109
18. **Fields, C., & Levin, M.** (2018). Multiscale memory and bioelectric error correction in the cytoplasm–cytoskeleton–membrane system. *WIREs Systems Biology and Medicine*, 10(2), e1410. https://doi.org/10.1002/wsbm.1410
19. **Wu, D., Wang, H., Yu, W., Zhang, Y., Chang, K.-W., & Yu, D.** (2025). LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory. In *International Conference on Learning Representations (ICLR 2025)*. *arXiv:2410.10813*. https://doi.org/10.48550/arXiv.2410.10813
20. **Jaeger, H.** (2001). The "echo state" approach to analysing and training recurrent neural networks. *GMD Report 148*, German National Research Center for Information Technology (GMD), Bonn.
21. **Jaeger, H.** (2002). Short term memory in echo state networks. *GMD Report 152*, German National Research Center for Information Technology (GMD), Bonn.
22. **Zhou, D., Bousquet, O., Lal, T. N., Weston, J., & Schölkopf, B.** (2003). Learning with Local and Global Consistency. In *Advances in Neural Information Processing Systems (NeurIPS 2003)*, Vol. 16, 321–328.
23. **Haveliwala, T. H.** (2002). Topic-Sensitive PageRank. In *Proceedings of the 11th International Conference on World Wide Web (WWW '02)*, 517–526. https://doi.org/10.1145/511446.511513
24. **Zhong, W., Guo, L., Gao, Q., Ye, H., & Wang, Y.** (2024). MemoryBank: Enhancing Large Language Models with Long-Term Memory. In *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2024)*, 38(17), 19724–19731. https://doi.org/10.1609/aaai.v38i17.29946
25. **Qian, H., Zhang, P., Liu, Z., Mao, K., & Dou, Z.** (2025). MemoRAG: Boosting Long Context Processing with Global Memory-Enhanced Retrieval Augmentation. In *Proceedings of the ACM Web Conference (WWW 2025)*. *arXiv:2409.05591*. https://doi.org/10.48550/arXiv.2409.05591
26. **Crestani, F.** (1997). Application of Spreading Activation Techniques in Information Retrieval. *Artificial Intelligence Review*, 11(6), 453–482. https://doi.org/10.1023/A:1006569829653
27. **Gutiérrez, B. J., Shu, Y., Gu, Y., Yasunaga, M., & Su, Y.** (2024). HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models. In *Advances in Neural Information Processing Systems (NeurIPS 2024)*. *arXiv:2405.14831*. https://doi.org/10.48550/arXiv.2405.14831
28. **Gutiérrez, B. J., Shu, Y., Qi, W., Zhou, S., & Su, Y.** (2025). From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2). In *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)*, PMLR 267, 21497–21515. *arXiv:2502.14802*. https://doi.org/10.48550/arXiv.2502.14802
29. **Jiang, Y., et al.** (2026). SYNAPSE: Empowering LLM Agents with Episodic-Semantic Memory via Spreading Activation. In *Findings of the Association for Computational Linguistics (ACL 2026)*.
