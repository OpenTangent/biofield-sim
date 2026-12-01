"""Regression tests for §6.2 reservoir grid provenance and eval_live anti-leakage hygiene (v1.0.0)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_reservoir_grid_v100_completeness_and_disjoint_splits():
    p = ROOT / "benchmark_results_reservoir_grid_v100.json"
    assert p.exists(), "benchmark_results_reservoir_grid_v100.json missing"
    d = json.loads(p.read_text(encoding="utf-8"))
    proto = d["protocol"]
    assert set(proto["val_seeds"]).isdisjoint(set(proto["test_seeds"]))
    assert len(d["grids"]["FHN"]) == 27
    assert len(d["grids"]["PHYSARUM"]) == 27
    assert len(d["grids"]["ESN_N64"]) == 27
    for key in ["FHN_best_MC", "FHN_best_NARMA", "PHYS_best_MC", "PHYS_best_NARMA", "ESN64_best_MC", "ESN64_best_NARMA"]:
        assert key in d["selected_test"]
        assert d["selected_test"][key]["test"]["mc_mean"]["0.0"] >= 0.0


def test_eval_live_anti_leakage_and_zero_split_overlap_n186():
    ev = ROOT / "eval_live"
    assert ev.exists()
    # Strictly no sealed answer keys, scrubbed dumps, or .env files inside git repo
    forbidden = list(ev.rglob("*sealed_key*")) + list(ev.rglob("*scrubbed_inputs*")) + list(ev.rglob("*.env"))
    assert not forbidden, f"Forbidden files found in eval_live: {forbidden}"

    split = json.loads((ev / "pilot_v039/dataset_split_manifest.json").read_text(encoding="utf-8"))
    h36 = json.loads((ev / "heldout_v2/heldout_36_manifest.json").read_text(encoding="utf-8"))
    h60 = json.loads((ev / "heldout_v2_1/heldout_60_manifest.json").read_text(encoding="utf-8"))
    w2 = json.loads((ev / "heldout_v2_1_wave2/wave2_disjoint_manifest.json").read_text(encoding="utf-8"))

    dev_ids = set(split["dev_pool_ids"])
    heldout_pool = set(split["heldout_pool_ids"])
    s36 = set(h36["selected_question_ids"])
    s60 = set(h60["selected_question_ids"])
    wg60 = set(w2["gemini_wave2_question_ids"])
    wh30 = set(w2["haiku_disjoint_question_ids"])

    assert len(dev_ids) == 101 and len(heldout_pool) == 399
    assert dev_ids.isdisjoint(heldout_pool)
    for name, s, expected in [("h36", s36, 36), ("h60", s60, 60), ("wg60", wg60, 60), ("wh30", wh30, 30)]:
        assert s.issubset(heldout_pool), f"{name} not subset of heldout_pool"
        assert len(s) == expected, f"{name} expected {expected}, got {len(s)}"
        assert s.isdisjoint(dev_ids), f"{name} overlaps dev_ids"

    slices = [s36, s60, wg60, wh30]
    for i in range(len(slices)):
        for j in range(i + 1, len(slices)):
            assert slices[i].isdisjoint(slices[j]), f"Slice {i} overlaps slice {j}"

    total_used = s36 | s60 | wg60 | wh30
    assert len(total_used) == 186
    assert len(heldout_pool - total_used) == 213


def test_wipe20_and_master_stats_artifacts_present():
    ev = ROOT / "eval_live"
    ms = json.loads((ev / "v100_master_stats.json").read_text(encoding="utf-8"))
    assert ms["disjointness_audit"]["total_unique_question_ids_across_4_disjoint_slices"] == 186
    assert ms["aggregates"]["pooled_disjoint_n186"]["n"] == 186
    assert "matched_denominator_ceilings" in ms and "native_longmemeval_s_reweighted" in ms
    w20 = json.loads((ev / "live_wipe_v2_20/wipe20_verified_audit.json").read_text(encoding="utf-8"))
    for vendor in ("gemini", "haiku"):
        for arm in ("arm_b1", "arm_b2", "arm_a"):
            assert w20[vendor]["arm_stats"][arm]["n"] == 20
    ext = json.loads((ev / "live_wipe_v2_20/wipe20_gpt4o_external_audit.json").read_text(encoding="utf-8"))
    assert ext["judge_model"] == "openai/gpt-4o-2024-08-06"
    assert ext["strictly_arm_and_vendor_blinded"] is True
    assert ext["total_trials_audited"] == 120
    for grp in ("gemini_all_n20", "haiku_all_n20"):
        for arm in ("arm_b1", "arm_b2", "arm_a"):
            assert ext[grp]["arm_stats"][arm]["total_stale_adoptions"] == 0
    assert ext["haiku_complete_sensitivity"]["n_scenarios"] == 13
    assert ext["haiku_all_6of6_sensitivity"]["n_scenarios"] == 17
    assert ext["haiku_excl_armA_incomplete_n18"]["n_scenarios"] == 18
    assert ext["haiku_excl_exogenous_sc07_n19"]["n_scenarios"] == 19
    assert ext["haiku_excl_exogenous_sc07_n19"]["excluded_scenarios"] == ["sc_07"]
