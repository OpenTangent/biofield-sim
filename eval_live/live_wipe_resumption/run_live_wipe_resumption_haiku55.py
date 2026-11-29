#!/usr/bin/env python3
"""Second-vendor cross-model replication of the Live §5.3 Wipe-Resumption & Goal-Switch Benchmark on anthropic/claude-haiku-5.5."""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_live_wipe_resumption_v100 as lw

MODEL_ID = "anthropic/claude-haiku-5.5"


def main():
    pre = lw.dex_sig()
    api_key = lw.read_openrouter_key()
    dex_base = json.loads((lw.DEX_PROD_DIR / "settings.json").read_text(encoding="utf-8"))

    orig_make = lw.make_settings
    def haiku_settings(arm_name: str, base_s: dict) -> dict:
        s = orig_make(arm_name, base_s)
        s["core"]["openrouter"]["model"] = MODEL_ID
        s["core"]["openrouter"]["thinking-level"] = "none"
        return s
    lw.make_settings = haiku_settings

    scenarios = lw.build_scenarios()
    traces_path = HERE / "live_wipe_resumption_haiku55_traces.jsonl"
    done_keys = set()
    cum_spend = [0.0]
    if traces_path.exists():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_keys.add((rec["scenario"], rec["wipe_phase"], rec["arm"]))
                cum_spend[0] += float(rec.get("cost_usd", 0.0) or 0.0)

    rng = random.Random(20261128)
    for sc in scenarios:
        for phase in ["wipe1_pre_switch", "wipe2_post_switch"]:
            arms = ["arm_b1", "arm_a"]
            rng.shuffle(arms)
            for arm in arms:
                if (sc["id"], phase, arm) in done_keys:
                    continue
                print(f"[Haiku5.5] Running {sc['id']} | {phase} | {arm} (cum=${cum_spend[0]:.4f})...", flush=True)
                sc_copy = dict(sc)
                sc_copy["id"] = f"h55_{sc['id']}"
                rec = lw.run_wipe_trial(sc_copy, phase, arm, api_key, dex_base, cum_spend, dry_run=False)
                rec["scenario"] = sc["id"]
                rec["model_id"] = MODEL_ID
                with open(traces_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                done_keys.add((sc["id"], phase, arm))
                print(
                    f"  -> F_C={rec['constraint_fidelity_count']}/6 ({rec['constraint_fidelity_pct']}%) "
                    f"stale={rec['stale_goal_intrusions']} dist={rec['distractor_intrusions']} "
                    f"N_calls={rec['retrieval_calls']} C_R={rec['total_tokens']} T_R={rec['wall_s']}s cost=${rec['cost_usd']:.5f}",
                    flush=True,
                )

    post = lw.dex_sig()
    rows = [json.loads(l) for l in traces_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = {"model_id": MODEL_ID, "dex_unchanged": (pre == post), "total_cost_usd": round(cum_spend[0], 6), "by_arm_phase": {}, "by_arm": {}}
    for arm in ["arm_b1", "arm_a"]:
        arows = [r for r in rows if r["arm"] == arm]
        n = len(arows)
        summary["by_arm"][arm] = {
            "n": n,
            "mean_fc_pct": round(sum(r["constraint_fidelity_pct"] for r in arows) / n, 2),
            "perfect_6of6_count": sum(1 for r in arows if r["constraint_fidelity_count"] == 6),
            "mean_precision_pct": round(sum(r["precision_pct"] for r in arows) / n, 2),
            "total_stale_intrusions": sum(r["stale_goal_intrusions"] for r in arows),
            "total_distractor_intrusions": sum(r["distractor_intrusions"] for r in arows),
            "mean_retrieval_calls": round(sum(r["retrieval_calls"] for r in arows) / n, 2),
            "mean_total_tokens": round(sum(r["total_tokens"] for r in arows) / n, 1),
            "mean_cost_usd": round(sum(r["cost_usd"] for r in arows) / n, 5),
            "mean_wall_s": round(sum(r["wall_s"] for r in arows) / n, 2),
            "kv_cache_invariant_all": all(r["kv_cache_invariant"] for r in arows),
        }
        for phase in ["wipe1_pre_switch", "wipe2_post_switch"]:
            prows = [r for r in arows if r["wipe_phase"] == phase]
            pn = len(prows)
            summary["by_arm_phase"][f"{arm}__{phase}"] = {
                "n": pn,
                "mean_fc_pct": round(sum(r["constraint_fidelity_pct"] for r in prows) / pn, 2),
                "perfect_6of6_count": sum(1 for r in prows if r["constraint_fidelity_count"] == 6),
                "total_stale_intrusions": sum(r["stale_goal_intrusions"] for r in prows),
                "mean_retrieval_calls": round(sum(r["retrieval_calls"] for r in prows) / pn, 2),
                "mean_total_tokens": round(sum(r["total_tokens"] for r in prows) / pn, 1),
                "mean_cost_usd": round(sum(r["cost_usd"] for r in prows) / pn, 5),
                "mean_wall_s": round(sum(r["wall_s"] for r in prows) / pn, 2),
            }

    (HERE / "live_wipe_resumption_haiku55_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== HAIKU 5.5 LIVE §5.3 WIPE-RESUMPTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
