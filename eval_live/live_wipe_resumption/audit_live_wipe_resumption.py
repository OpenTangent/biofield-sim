#!/usr/bin/env python3
"""
Rigorous transcript-verified statistical analyzer for the Live §5.3 Wipe-Resumption & Goal-Switch Benchmark
across both google/gemini-4-hydrogen and anthropic/claude-haiku-5.5.
- Distinguishes active cited constraints from explicit 'Excluded / Not included / Other projects' footers.
- Prints every single non-zero intrusion (if any remain after footer stripping) for verbatim human audit.
- Computes paired bootstrap 95% CIs (10,000 resamples) and exact two-sided sign-test p-values on
  F_C, N_calls, C_R (total tokens), T_R (wall-clock seconds), and billed USD.
"""
import json
import math
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

EXCL_SPLIT_RE = re.compile(
    r"(?im)^(?:\*{0,2}|#{1,4}\s*)(?:excluded|not included|omitted|intentionally excluded|rules excluded|other projects|completed/other)",
)


def strip_excluded_section(text: str) -> tuple[str, str]:
    m = EXCL_SPLIT_RE.search(text or "")
    if m:
        return text[:m.start()], text[m.start():]
    return text or "", ""


def paired_boot(diffs: list[float], n_boot: int = 10000, seed: int = 20261128) -> dict:
    rng = random.Random(seed)
    n = len(diffs)
    mean_d = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    wins = sum(1 for d in diffs if d < 0)
    losses = sum(1 for d in diffs if d > 0)
    ties = sum(1 for d in diffs if d == 0)
    nt = wins + losses
    sign_p = 1.0 if nt == 0 else min(1.0, 2.0 * sum(math.comb(nt, i) for i in range(min(wins, losses) + 1)) / (2 ** nt))
    return {
        "mean_diff": round(mean_d, 5),
        "ci95": [round(boots[int(0.025 * n_boot)], 5), round(boots[int(0.975 * n_boot)], 5)],
        "arm_a_lower_count": wins,
        "arm_b1_lower_count": losses,
        "ties": ties,
        "sign_p": round(sign_p, 4),
    }


def analyze_file(label: str, path: Path) -> dict | None:
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) < 24:
        print(f"[{label}] incomplete ({len(rows)}/24 rows)")
        return None

    # Build scenario gold/stale maps from run_live_wipe_resumption_v100
    import sys
    sys.path.insert(0, str(HERE))
    import run_live_wipe_resumption_v100 as lw
    sc_map = {sc["id"]: sc for sc in lw.build_scenarios()}

    by_key = {}
    verified_intrusions = []
    for r in rows:
        sc = sc_map[r["scenario"]]
        gold = set(sc["gold_a_codes"] if r["wipe_phase"] == "wipe1_pre_switch" else sc["gold_b_codes"])
        stale = set(sc["gold_b_codes"] if r["wipe_phase"] == "wipe1_pre_switch" else sc["gold_a_codes"])
        dist = set(sc["distractor_codes"])

        active_txt, excl_txt = strip_excluded_section(r.get("final_answer", ""))
        cited_active = set(re.findall(r"RULE-\d{3}", active_txt))
        tp = sorted(cited_active & gold)
        st_in = sorted(cited_active & stale)
        ds_in = sorted(cited_active & dist)
        r_ver = dict(r)
        r_ver["ver_fc_count"] = len(tp)
        r_ver["ver_fc_pct"] = round(100.0 * len(tp) / len(gold), 2)
        r_ver["ver_stale"] = len(st_in)
        r_ver["ver_dist"] = len(ds_in)
        r_ver["ver_precision_pct"] = round(100.0 * len(tp) / len(cited_active), 2) if cited_active else 0.0
        r_ver["had_excluded_footer"] = bool(excl_txt)
        by_key[(r["scenario"], r["wipe_phase"], r["arm"])] = r_ver
        if st_in or ds_in:
            verified_intrusions.append({
                "scenario": r["scenario"], "phase": r["wipe_phase"], "arm": r["arm"],
                "stale": st_in, "dist": ds_in, "active_excerpt": active_txt[:500],
            })

    pairs = sorted({(r["scenario"], r["wipe_phase"]) for r in rows})
    d_calls, d_toks, d_wall, d_cost, d_fc = [], [], [], [], []
    for sc_id, ph in pairs:
        ra = by_key[(sc_id, ph, "arm_a")]
        rb = by_key[(sc_id, ph, "arm_b1")]
        d_calls.append(ra["retrieval_calls"] - rb["retrieval_calls"])
        d_toks.append(ra["total_tokens"] - rb["total_tokens"])
        d_wall.append(ra["wall_s"] - rb["wall_s"])
        d_cost.append(ra["cost_usd"] - rb["cost_usd"])
        d_fc.append(ra["ver_fc_pct"] - rb["ver_fc_pct"])

    res = {"label": label, "n_pairs": len(pairs), "arms": {}, "paired_A_minus_B1": {}, "verified_intrusions": verified_intrusions}
    for arm in ["arm_b1", "arm_a"]:
        arows = [by_key[(s, p, arm)] for s, p in pairs]
        n = len(arows)
        res["arms"][arm] = {
            "mean_fc_pct": round(sum(x["ver_fc_pct"] for x in arows) / n, 2),
            "perfect_6of6": sum(1 for x in arows if x["ver_fc_count"] == 6),
            "total_stale_intrusions": sum(x["ver_stale"] for x in arows),
            "total_dist_intrusions": sum(x["ver_dist"] for x in arows),
            "mean_precision_pct": round(sum(x["ver_precision_pct"] for x in arows) / n, 2),
            "mean_retrieval_calls": round(sum(x["retrieval_calls"] for x in arows) / n, 2),
            "mean_total_tokens": round(sum(x["total_tokens"] for x in arows) / n, 1),
            "mean_wall_s": round(sum(x["wall_s"] for x in arows) / n, 2),
            "mean_cost_usd": round(sum(x["cost_usd"] for x in arows) / n, 5),
            "total_cost_usd": round(sum(x["cost_usd"] for x in arows), 5),
            "kv_cache_invariant_all": all(x["kv_cache_invariant"] for x in arows),
        }
    res["paired_A_minus_B1"] = {
        "retrieval_calls": paired_boot(d_calls),
        "total_tokens": paired_boot(d_toks),
        "wall_s": paired_boot(d_wall),
        "cost_usd": paired_boot(d_cost),
        "fc_pct": paired_boot(d_fc),
    }
    return res


def main():
    out = {}
    for label, fn in [
        ("gemini_4_hydrogen", "live_wipe_resumption_traces.jsonl"),
        ("claude_haiku_5_5", "live_wipe_resumption_haiku55_traces.jsonl"),
    ]:
        r = analyze_file(label, HERE / fn)
        if r:
            out[label] = r
    (HERE / "live_wipe_resumption_verified_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
