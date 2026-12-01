"""Automated regression guards verifying paper/manuscript.md matches primary JSON exports
and that the Wipe-20 2x2 factorial audit passes all prompt-parity and KV-cache invariants.

Author: Andrew Craucamp (AI implementation & audit assistance: Amity / Open Amity)
"""
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
MANUSCRIPT = PAPER / "manuscript.md"
METADATA = PAPER / "PREPRINT_SUBMISSION_METADATA.md"


def _r_int(val: float) -> str:
    n = int(Decimal(str(val)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return f"{n:,}"


def _r_dec(val: float, places: int) -> str:
    q = Decimal("1." + "0" * places) if places > 0 else Decimal("1")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def test_trial_counts_disclosures_and_no_stale_falsehoods():
    md = MANUSCRIPT.read_text(encoding="utf-8")
    meta = METADATA.read_text(encoding="utf-8")

    # Exact 974 = 938 blind gpt-4o + 36 exploratory pilot_12 flash-lite
    for txt in (md, meta):
        assert "974 live" in txt
        assert "938" in txt
        assert "36 exploratory" in txt
        assert "894 live" not in txt
        assert "unmodified official" not in txt.lower()
        assert "182/186" in txt
        assert "97.85%" in txt
        assert "15/182" in txt
        assert "8.24%" in txt
        assert "91.76%" in txt

    # M1: intra-arm KV-cache invariance separated from cross-arm system-prompt identity
    assert "identical system prompt (verified 100% KV-cache invariant)" not in md
    assert "Intra-arm KV-cache prefix invariance" in md
    assert "Cross-arm system-prompt identity" in md

    # M2: custom JSON grading rubric & rescore_gpt4o_official.py provenance
    assert "score_confirmatory_v21_heldout60.py" in md
    assert "rescore_gpt4o_official.py" in md
    assert "3,500 chars/session" in md
    assert "4,500 chars/session" in md

    # M6: pilot_12 raw flash-lite scores reported alongside transcript-verified adjustments
    p12 = json.loads((ROOT / "eval_live/pilot_v039/pilot_12_scored_results.json").read_text(encoding="utf-8"))
    assert p12["aggregate"]["arm_nomem"]["correct_total"] == "3/12"
    assert p12["aggregate"]["arm_on"]["correct_total"] == "8/12"
    assert p12["aggregate"]["arm_off"]["correct_total"] == "9/12"
    assert "25.0%` (3/12)" in md
    assert "66.7%` (8/12)" in md
    assert "75.0%` (9/12)" in md
    assert "item_06" in md and "item_10" in md

    # Minor 5: §1 citation range & complete 9-author Ref 29
    assert "[11–13, 15, 16, 24, 25, 27–29]" in md
    assert "[11–13, 15, 16, 23–27]" not in md
    assert "Zhou, Y., Zhang, R., Abate, Y., & Liu, T." in md


def test_table3_setpoint_exact_vstar_and_baselines():
    md = MANUSCRIPT.read_text(encoding="utf-8")
    sp = json.loads((ROOT / "benchmark_results_setpoint_v100.json").read_text(encoding="utf-8"))

    # Exact closed-form V* for alpha = 0.75 (Minor 1)
    a75_pa = sp["part_a_1hop"]["convergent_ppr"]["alpha=0.75"]["closed_form"]["1100"]
    a75_pb = sp["part_b_sparse_2hop"]["convergent_ppr"]["alpha=0.75"]["closed_form"]["1100"]
    assert _r_dec(a75_pa["recall_at_8"], 3) == "0.608"
    assert _r_dec(a75_pb["recall_at_6"], 3) == "0.956"
    assert _r_dec(a75_pb["hop2_recall_at_6"], 3) == "0.911"
    assert _r_dec(a75_pb["stale_intrusion_rate_top6"], 3) == "0.033"

    expected_a75_row = (
        f"| Convergent PPR ($\\alpha = 0.75$, exact $V^*$)‡ | **0.984 ($<1$)** | "
        f"{_r_dec(a75_pa['recall_at_8'], 3)} $\\pm$ {_r_dec(a75_pa['recall_at_8_sd'], 3)} | "
        f"{_r_dec(a75_pb['recall_at_6'], 3)} | {_r_dec(a75_pb['hop2_recall_at_6'], 3)} | "
        f"{_r_dec(a75_pb['stale_intrusion_rate_top6'], 3)} |"
    )
    assert expected_a75_row in md, f"Missing exact alpha=0.75 V* row: {expected_a75_row}"

    # Verify non-monotonic K=100 peak (0.978) & K=200 (0.967) plus t=800 condnorm collapse (0.283)
    assert _r_dec(sp["part_b_sparse_2hop"]["convergent_ppr"]["alpha=0.75"]["k_sweep"]["K=100"]["1100"]["recall_at_6"], 3) == "0.978"
    assert _r_dec(sp["part_b_sparse_2hop"]["convergent_ppr"]["alpha=0.75"]["k_sweep"]["K=200"]["1100"]["recall_at_6"], 3) == "0.967"
    assert _r_dec(sp["part_a_1hop"]["baselines"]["1hop_condnorm"]["800"]["recall_at_8"], 3) == "0.283"
    assert "0.978" in md and "0.967" in md and "0.283" in md


def test_table4_longmemeval_matches_master_stats_and_no_blended_usd():
    md = MANUSCRIPT.read_text(encoding="utf-8")
    ms = json.loads((ROOT / "eval_live/v100_master_stats.json").read_text(encoding="utf-8"))

    # Pooled n=186 counts & Holm-5 efficiency reporting
    p186 = ms["aggregates"]["pooled_disjoint_n186"]
    assert p186["arms"]["arm_b0"]["correct"] == 130
    assert p186["arms"]["arm_b1"]["correct"] == 147
    assert p186["arms"]["arm_a"]["correct"] == 149
    assert "130/186 (69.9%" in md
    assert "147/186 (79.0%" in md
    assert "149/186 (80.1%" in md

    eff = p186["contrasts_eff"]["A_vs_B1"]
    assert f"{eff['tool_calls']['pct_change']:.2f}%" in md  # -14.07%
    assert f"+{eff['total_ptok']['pct_change']:.2f}%" in md  # +1.84%
    assert f"+{eff['uncached_ptok']['pct_change']:.2f}%" in md  # +4.85%
    assert f"+{eff['cost_usd']['pct_change']:.2f}%" in md  # +6.61%
    assert f"{eff['wall_s']['pct_change']:.2f}%" in md  # -4.26%

    # Clean v2.1 Disjoint Subtotal (n=150) present in Table 4 (M7)
    v21 = ms["aggregates"]["v21_all_disjoint_n150"]
    assert v21["arms"]["arm_b0"]["pct"] == 70.0
    assert round(v21["arms"]["arm_b1"]["pct"], 1) == 79.3
    assert round(v21["arms"]["arm_a"]["pct"], 1) == 80.7
    assert round(v21["contrasts_acc"]["A_vs_B1"]["mcnemar_p"], 4) == 0.8145
    assert "v2.1` Disjoint Subtotal" in md
    assert "70.0% / 79.3% / **80.7%**" in md
    assert "0.8145" in md

    # No cross-vendor blended USD means on pooled Table 4 rows
    for blended in ("\\$0.01745", "\\$0.01456", "\\$0.01552"):
        assert blended not in md, f"Blended cross-vendor USD {blended} should be removed from Table 4"

    # Gemini Holm-5 cost p=0.0002 cited
    assert ms["aggregates"]["gemini_disjoint_n156"]["contrasts_eff"]["A_vs_B1"]["cost_usd"]["holm_p_5m"] == 0.0002
    assert "Holm-5 $p = 0.0002$" in md


def test_table6_and_6b_wipe20_n18_fixed_and_n19_added():
    md = MANUSCRIPT.read_text(encoding="utf-8")
    ext = json.loads((ROOT / "eval_live/live_wipe_v2_20/wipe20_gpt4o_external_audit.json").read_text(encoding="utf-8"))

    # M3: All 8 fixed cells in Haiku n=18
    n18 = ext["haiku_excl_armA_incomplete_n18"]["arm_stats"]
    assert f"{_r_int(n18['arm_b1']['mean_reasoning_tokens'])} / {_r_int(n18['arm_b1']['mean_visible_output'])}" == "656 / 1,094"
    assert f"{_r_dec(n18['arm_b2']['mean_retrieval_calls'], 2)} ({_r_dec(n18['arm_b2']['mean_rounds'], 2)})" == "2.33 (2.11)"
    assert f"{_r_int(n18['arm_b2']['mean_reasoning_tokens'])} / {_r_int(n18['arm_b2']['mean_visible_output'])}" == "652 / 1,047"
    assert f"{_r_dec(n18['arm_a']['mean_retrieval_calls'], 2)} ({_r_dec(n18['arm_a']['mean_rounds'], 2)})" == "1.94 (2.11)"
    assert f"{_r_int(n18['arm_a']['mean_reasoning_tokens'])} / {_r_int(n18['arm_a']['mean_visible_output'])}" == "501 / 953"

    for token in ("656 / 1,094", "2.33 (2.11)", "652 / 1,047", "1.94 (2.11)", "501 / 953"):
        assert token in md, f"Fixed Haiku n=18 cell '{token}' missing from manuscript.md"
    for bad in ("661 / 1,093", "2.33 (2.17)", "665 / 1,044", "1.94 (2.00)", "522 / 976"):
        assert bad not in md, f"Stale mis-transcribed Haiku n=18 cell '{bad}' still in manuscript.md"

    # M3: Haiku n=19 sensitivity rows present in Table 6 & Table 6b
    n19 = ext["haiku_excl_exogenous_sc07_n19"]
    assert n19["n_scenarios"] == 19
    assert n19["excluded_scenarios"] == ["sc_07"]
    lat_c = n19["contrasts"]["A_vs_B1"]["wall_s"]
    assert lat_c["pct_change"] == -20.29
    assert (lat_c["wins"], lat_c["losses"], lat_c["ties"]) == (17, 2, 0)
    assert round(lat_c["p_holm"], 4) == 0.0087
    assert "97.4% (18/19)" in md
    assert "-20.3% (17/2/0)" in md
    assert "0.0007 / 0.0087" in md
    assert "-20.29%" in md


def test_wipe20_2x2_factorial_invariants_and_table6c_consistency():
    md = MANUSCRIPT.read_text(encoding="utf-8")
    fac = json.loads(
        (ROOT / "eval_live/live_wipe_v2_20/wipe20_factorial_haiku55_factorial_gpt4o_audit.json").read_text(encoding="utf-8")
    )

    # Strict design, prompt-parity, KV-cache, and zero-stale invariants
    assert fac["design"] == "2x2_factorial_williams_latin_square"
    assert fac["model_id"] == "anthropic/claude-haiku-5.5"
    assert fac["judge_model"] == "openai/gpt-4o-2024-08-06"
    assert fac["judge_temperature"] == 0.0
    assert fac["strictly_arm_blinded_randomized_grading"] is True
    assert fac["total_trials"] == 80
    assert fac["dex_unchanged"] is True

    parity = fac["prompt_parity_audit"]
    assert parity["n_scenarios"] == 20
    assert parity["arm_a_prime_eq_arm_b1_sys_hash"] == 20
    assert parity["arm_a_both_eq_arm_a_ppr_sys_hash"] == 20
    assert parity["kv_cache_invariant_all"] is True

    assert len(fac["trials"]) == 80
    assert all(t["kv_cache_invariant"] is True for t in fac["trials"])
    assert sum(t["stale_adoption_count"] for t in fac["trials"]) == 0
    assert all(t["distractor_adoptions"] is False for t in fac["trials"])

    # Verify PPR-alone 3 zero-tool failures (sc_02, sc_07, sc_19) & arm_a_both 20/20 perfection
    ppr_zero = sorted(t["scenario"] for t in fac["trials"] if t["arm"] == "arm_a_ppr" and t["retrieval_calls"] == 0)
    assert ppr_zero == ["sc_02", "sc_07", "sc_19"]
    for t in fac["trials"]:
        if t["arm"] == "arm_a_ppr" and t["scenario"] in ppr_zero:
            assert t["active_count"] == 4
    assert fac["all_n20"]["arm_stats"]["arm_a_both"]["perfect_6of6"] == 20
    assert fac["all_n20"]["arm_stats"]["arm_a_both"]["zero_tool_count"] == 0
    assert fac["excl_exogenous_empty_sensitivity"]["excluded_scenarios"] == ["sc_07"]
    assert fac["all_6of6_sensitivity"]["n_scenarios"] == 17

    # Key Table 6c & §6.9.2 numbers match primary JSON
    fx20 = fac["all_n20"]["factorial_2x2_effects"]
    fx17 = fac["all_6of6_sensitivity"]["factorial_2x2_effects"]
    pw20 = fac["all_n20"]["pairwise_contrasts"]

    assert fx20["main_ppr"]["calls"]["mean_effect"] == -0.725
    assert _r_dec(fx20["main_ppr"]["calls"]["p_sign_holm12"], 4) == "0.0087"
    assert _r_dec(fx20["main_ppr"]["calls"]["p_wilcoxon_holm12"], 4) == "0.0169"
    assert _r_dec(fx20["main_ppr"]["prompt_tokens"]["p_wilcoxon_holm12"], 4) == "0.0233"
    assert _r_dec(fx20["main_ppr"]["cost_usd"]["p_wilcoxon_holm12"], 4) == "0.0244"
    assert _r_dec(fx20["interaction_ppr_x_priming"]["prompt_tokens"]["p_wilcoxon_holm12"], 4) == "0.0186"
    assert _r_dec(fx20["interaction_ppr_x_priming"]["cost_usd"]["p_wilcoxon_holm12"], 4) == "0.0244"

    assert _r_dec(fx17["main_priming"]["wall_s"]["mean_effect"], 2) == "-1.23"
    assert _r_dec(fx17["main_priming"]["wall_s"]["p_wilcoxon_holm12"], 4) == "0.0309"
    assert _r_dec(fx17["main_ppr"]["wall_s"]["mean_effect"], 2) == "-0.27"
    assert _r_dec(fx17["main_ppr"]["wall_s"]["p_wilcoxon_holm12"], 3) == "0.674"

    assert pw20["ppr_vs_b1"]["calls"]["pct_change"] == -41.51
    assert _r_dec(pw20["ppr_vs_b1"]["calls"]["p_sign_holm24"], 4) == "0.0302"
    assert pw20["both_vs_b1"]["calls"]["pct_change"] == -35.85
    assert (pw20["both_vs_b1"]["calls"]["wins"], pw20["both_vs_b1"]["calls"]["losses"], pw20["both_vs_b1"]["calls"]["ties"]) == (14, 0, 6)
    assert _r_dec(pw20["both_vs_b1"]["calls"]["p_sign_holm24"], 4) == "0.0029"
    assert _r_dec(pw20["both_vs_b1"]["calls"]["p_wilcoxon_holm24"], 4) == "0.0150"

    for tok in (
        "Table 6c",
        "figure5_wipe20_factorial.png",
        "-0.725",
        ".0087",
        ".0169",
        ".0233",
        ".0244",
        "+10,989",
        ".0186",
        "-1.23 s",
        ".0309",
        "-41.51%",
        ".0302",
        "-35.85%",
        "14/0/6",
        ".0029",
        ".0150",
        "100.0% (20/20)",
    ):
        assert tok in md, f"Factorial metric '{tok}' missing from manuscript.md"


def test_figures_and_pdf_metadata_present():
    for fig in (
        "figure1_architecture.png",
        "figure2_setpoint_convergence.png",
        "figure3_longmemeval_v100.png",
        "figure4_wipe20_live.png",
        "figure5_wipe20_factorial.png",
    ):
        p = PAPER / fig
        assert p.exists() and p.stat().st_size > 100_000, f"Figure missing or tiny: {p}"

    pdf = PAPER / "manuscript.pdf"
    assert pdf.exists() and pdf.stat().st_size > 1_000_000
    if shutil.which("pdfinfo"):
        info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
        assert "Author:          Andrew Craucamp" in info or "Author:" in info and "Andrew Craucamp" in info
        assert "Morphological Memory: Evaluating Basal-Cognition Priors" in info


def test_top_level_and_eval_readmes_match_v100_manuscript():
    """R4-1 regression guard: README.md and eval_live/README.md cannot drift from v1.0.0."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    eval_readme = (ROOT / "eval_live/README.md").read_text(encoding="utf-8")

    # Exact 974 = 938 blind gpt-4o + 36 exploratory pilot_12 across both READMEs
    for txt, name in ((readme, "README.md"), (eval_readme, "eval_live/README.md")):
        assert "974" in txt, f"{name} missing 974 total live trials"
        assert "938" in txt, f"{name} missing 938 blind gpt-4o trials"
        assert "36" in txt and "pilot_12" in txt, f"{name} missing 36 exploratory pilot_12 trials"
        assert "894" not in txt, f"{name} still has stale 894 trial count"
        assert "858" not in txt, f"{name} still has stale 858 trial count"
        assert "2×2 factorial" in txt or "2x2 factorial" in txt, f"{name} missing 2x2 factorial"
        assert "wipe20_factorial_haiku55_factorial_gpt4o_audit.json" in txt, f"{name} missing factorial JSON"
        assert "run_wipe20_factorial_ablation.py --recompute-stats-only" in txt, f"{name} missing factorial recompute cmd"

    # Top-level README specific guards against retracted Round 3 defects
    assert "1 December 2026" in readme
    assert "30 November 2026" not in readme
    assert "true power-law ACT-R+Fan" not in readme
    assert "ACT-R–inspired power-law + Bayes-PMI" in readme
    for retracted in ("$0.01456", "$0.01745", "$0.02018", "$0.01111"):
        assert retracted not in readme, f"Retracted or stale cost {retracted} found in README.md"
    assert "$0.01685" in readme and "$0.02017" in readme
    assert "$0.00267" in readme and "$0.00333" in readme
    assert "182/186" in readme and "8.24%" in readme and "91.76%" in readme
    assert "Holm-5 $p = 0.0002$" in readme
    assert "4 \\times 10^{-5}" not in readme
    assert "Table 6c" in readme and "Figure 5" in readme
    assert "paper/REVISION_AUDIT_2026-12-01.md" in readme
    assert "paper/REVISION_AUDIT_2026-11-30.md" not in readme or "superseding" in readme


def test_round4_mechanistic_statistical_and_prose_polish_guards():
    """R4-2, R4-3, and Minor Polish Items 1-2 guards against manuscript regressions."""
    md = MANUSCRIPT.read_text(encoding="utf-8")
    fac = json.loads(
        (ROOT / "eval_live/live_wipe_v2_20/wipe20_factorial_haiku55_factorial_gpt4o_audit.json").read_text(encoding="utf-8")
    )

    # R4-2: Verify 15/20 duplicate vs 5/20 ('B1','B2') priming split directly from JSON and manuscript
    by_sc = {}
    for t in fac["trials"]:
        by_sc.setdefault(t["scenario"], {})[t["arm"]] = t
    b1b2 = sorted(sc for sc, arms in by_sc.items() if tuple(sorted(arms["arm_a_both"]["priming_tags"])) == ("B1", "B2"))
    dup = [sc for sc in sorted(by_sc) if sc not in b1b2]
    assert b1b2 == ["sc_03", "sc_04", "sc_05", "sc_07", "sc_12"]
    assert len(dup) == 15
    assert round(sum(by_sc[sc]["arm_a_both"]["retrieval_calls"] for sc in b1b2) / len(b1b2), 2) == 1.80
    both_dup_ptok = sum(by_sc[sc]["arm_a_both"]["prompt_tokens"] for sc in dup) / len(dup)
    ppr_dup_ptok = sum(by_sc[sc]["arm_a_ppr"]["prompt_tokens"] for sc in dup) / len(dup)
    assert round(both_dup_ptok, 1) == 25353.8
    assert round(ppr_dup_ptok, 1) == 22742.8
    assert round(both_dup_ptok - ppr_dup_ptok) == 2611

    for tok in ("15/20", "7/20", "8/20", "25,353.8", "22,742.8", "+2,611", "5/20", "sc_03", "sc_12", "1.80", "deduplicat"):
        assert tok in md, f"R4-2 mechanistic disclosure token '{tok}' missing from manuscript.md"

    # R4-3: Explicit contrast formulas, un-halved Delta-Delta, n=17 interaction row, ITT vs per-protocol
    fx17_int = fac["all_6of6_sensitivity"]["factorial_2x2_effects"]["interaction_ppr_x_priming"]
    assert _r_dec(fx17_int["calls"]["mean_effect"], 3) == "0.353"
    assert _r_int(fx17_int["prompt_tokens"]["mean_effect"]) == "7,796"
    assert _r_dec(fx17_int["cost_usd"]["mean_effect"], 5) == "0.00080"
    assert _r_dec(fx17_int["wall_s"]["mean_effect"], 2) == "0.98"

    for tok in (
        "\\text{Main}_{\\mathrm{PPR}, i}",
        "\\text{Int}_{\\mathrm{PPR}\\times\\mathrm{Prime}, i}",
        "un-halved difference-in-differences",
        "Yates",
        "post-treatment per-protocol sensitivity cohort",
        "+0.353",
        "+7,796",
        "+\\$0.00080",
        "+0.98 s",
        "-1.13 s",
        "0.0661",
        "-1.00 s",
        "0.1266",
    ):
        assert tok in md, f"R4-3 statistical clarity token '{tok}' missing from manuscript.md"

    # Verify Figure 5 script uses strictly uniform Wilcoxon Holm-12 without silent test-switching
    fig5_src = (PAPER / "render_figure5_wipe20_factorial.py").read_text(encoding="utf-8")
    assert "min(p_w, p_s)" not in fig5_src
    assert "un-halved ΔΔ" in fig5_src and "2× Yates" in fig5_src

    # Minor Items 1 & 2: No raw dex_unchanged, no rounding slips, explicit n=186 vs n=182 wake-up denominator
    assert "dex_unchanged" not in md
    for bad_prose in ("$0.02018", "$0.01111", "-20.7%", "-17.6%", "+1,736.9"):
        assert bad_prose not in md, f"Stale Round 4 prose slip '{bad_prose}' still in manuscript.md"
    for good_prose in ("$0.02017", "-20.5%", "-17.5%", "$0.01110", "+1,736.7", "+1,774.9", "4.87"):
        assert good_prose in md, f"Fixed Round 4 prose value '{good_prose}' missing from manuscript.md"
