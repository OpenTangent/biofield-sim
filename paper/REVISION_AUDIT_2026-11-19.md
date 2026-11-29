# v0.8.0 (Local Review Draft) manuscript update audit — 19 November 2026

**Status:** local co-author review draft (`manuscript.md`, `manuscript.html`, `manuscript.pdf`). Nothing committed, pushed to GitHub, or deposited to Zenodo; public Zenodo record remains `v0.7.0` (`10.5281/zenodo.23183742`) pending project-owner review.

## Summary of Scientific Additions

1. **Added §6.6 (`Exploratory LLM-in-the-Loop Feasibility Pilot`) and Table 4:** Reports all 36 arm-blinded trials (`12 stratified LongMemEval dev items × 3 arms`; `399` held-out items sealed untouched under seed `20261118`) executed on 18 November 2026 against a SHA-256-frozen Open Amity `v0.3.9` snapshot (`google/gemini-4-hydrogen` via OpenRouter, `thinking-level: low`).
2. **Dual Scoring Transparency:** Reports both raw automated arm-blinded judge accuracy (`google/gemini-3.5-flash-lite`, `temp = 0.0`: `8/12` ON, `9/12` OFF, `3/12` No-Memory) and verbatim transcript-verified accuracy (`9/12` ON, `9/12` OFF, `2/12` No-Memory), documenting both judge discrepancies (`item_10` abstention false negative on ON; `item_06` generic-advice false positive on No-Memory).
3. **Bounded Claims & Negative/Null Findings Preserved:** Retains all v0.5 negative reservoir baselines, v0.6 negative literal-flux findings, and v0.7 mixed normalisation ablations. Explicitly frames the live ON-versus-OFF result as an overall `9/12` tie with `+4.6%` (`+1,019` tokens, `+$0.0022/query`) wake-up prompt overhead on uncoupled retrospective lookups, paired with a specific `1–0` advantage on open-ended unprompted personalisation (`item_06`, where OFF invoked `0` retrieval tools).
4. **Updated Abstract, §§3.5, 4.1, 4.2, 6, 7, 8, Code Availability and Reference [19]:** Replaces outdated statements that no LLM-in-the-loop test has been run, distinguishes `biofield_sim` dense matrices from Open Amity `v0.3.9`'s SQLite edge store with 2-hop subgraph bounding above 2,000 nodes, and adds Wu et al. (ICLR 2025, `arXiv:2410.10813`) as Reference [19].

## Artifact Provenance (SHA-256)

- Frozen Open Amity `v0.3.9` `src/core/morphological_layer.py`: `23942592aba63e5d897523f9fc624cfe54da2f35bb7503dc55b157b2ec9c962e`
- Frozen Open Amity `v0.3.9` `src/core/mempalace_manager.py`: `2daf20fe5fe584218061777d4289b031df803f9a9ae3771b7a78102694d337a9`
- `run_pilot12_blinded.py`: `f7d91281acb34447248e9daa978cf2b109adb7df4115aa04fdc3c6a52b37a48e`
- `score_pilot12_blinded.py`: `ad6338149d326321df5b874e3af09adcb7c5e5853cf3a1c0951b9be48b8c97a8`
- `pilot_v039/dataset_split_manifest.json`: `524aa2efc87d9085e9ae05abc9d8813c6a4128de241ff7d8c0ba667b6a5c558b`
- `pilot_v039/pilot_12_run_summary.json`: `80cdef455fe28af859aebee03ce698b17f3905da34e733964ae0a3be625a6318`
- `pilot_v039/pilot_12_scored_results.json`: `46ca27f4497595bea0c8796f16fb795e2626dd57d89a4e44f8d51247a60c429d`
