#!/usr/bin/env python3
"""
Master Zero-Pseudoreplication Statistical Aggregator for LongMemEval v1.0.0
Author: Andrew Craucamp (AI implementation & audit assistance: Amity / Open Amity)
"""
import argparse
import json
import math
import os
import pathlib
import statistics
from collections import defaultdict

DEFAULT_EVAL_ROOT = pathlib.Path(
    os.environ.get(
        "BIOFIELD_EVAL_ROOT",
        str(pathlib.Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"),
    )
)

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z*z/n
    c = (p + z*z/(2.0*n)) / d
    m = z * math.sqrt((p*(1.0-p) + z*z/(4.0*n)) / n) / d
    return [round(max(0.0, c - m)*100.0, 2), round(min(1.0, c + m)*100.0, 2)]

def mcnemar_exact(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)

def wilcoxon_paired(a_vals, b_vals):
    """Exact for n<=20 nonzero diffs, continuity-corrected normal approx for n>20."""
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    a_lt_b = sum(1 for d in diffs if d < -1e-12)
    a_gt_b = sum(1 for d in diffs if d > 1e-12)
    mean_diff = statistics.mean(diffs) if diffs else 0.0
    med_diff = statistics.median(diffs) if diffs else 0.0
    if n == 0:
        return {"n_nz": 0, "p": 1.0, "a_lt_b": 0, "a_gt_b": 0, "mean_diff": 0.0, "median_diff": 0.0}
    # Assign average ranks to |d|
    abs_sorted = sorted((abs(d), i) for i, d in enumerate(nz))
    ranks = [0.0] * n
    tie_groups = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_sorted[j+1][0] - abs_sorted[i][0]) < 1e-12:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for idx in range(i, j + 1):
            ranks[abs_sorted[idx][1]] = avg_rank
        if j > i:
            tie_groups.append(j - i + 1)
        i = j + 1
    w_pos = sum(r for r, d in zip(ranks, nz) if d > 0)
    w_neg = sum(r for r, d in zip(ranks, nz) if d < 0)
    w = min(w_pos, w_neg)
    if n <= 20 and not tie_groups:
        # exact DP over integer ranks 1..n
        max_s = n * (n + 1) // 2
        dp = [0] * (max_s + 1)
        dp[0] = 1
        for r in range(1, n + 1):
            for s in range(max_s, r - 1, -1):
                dp[s] += dp[s - r]
        tail = sum(dp[:int(round(w)) + 1]) / (2 ** n)
        p = min(1.0, 2.0 * tail)
    else:
        mu = n * (n + 1) / 4.0
        tie_corr = sum(t**3 - t for t in tie_groups) / 48.0
        var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr
        if var <= 0:
            p = 1.0
        else:
            z = (abs(w - mu) - 0.5) / math.sqrt(var)
            z = max(0.0, z)
            p = math.erfc(z / math.sqrt(2.0))
    return {
        "n_nz": n,
        "p": round(p, 6),
        "a_lt_b": a_lt_b,
        "a_gt_b": a_gt_b,
        "mean_diff": round(mean_diff, 4),
        "median_diff": round(med_diff, 4),
    }

def holm(pvals):
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0]*m
    running_max = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, pvals[i] * (m - rank))
        running_max = max(running_max, val)
        adj[i] = round(running_max, 6)
    return adj

def load_jsonl(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text().splitlines() if l.strip()]

def extract_tokens(usage):
    if not isinstance(usage, dict):
        return (0, 0, 0, 0, 0, 0.0)
    ptok = int(usage.get("prompt_tokens", 0) or 0)
    ctok = int(usage.get("cached_tokens", 0) or 0)
    if ctok == 0:
        ptd = usage.get("prompt_tokens_details") or {}
        if isinstance(ptd, dict):
            ctok = int(ptd.get("cached_tokens", 0) or 0)
    unc = max(0, ptok - ctok)
    rtok = int(usage.get("reasoning_tokens", 0) or 0)
    comp = int(usage.get("completion_tokens", 0) or 0)
    if rtok == 0:
        ctd = usage.get("completion_tokens_details") or {}
        if isinstance(ctd, dict):
            rtok = int(ctd.get("reasoning_tokens", 0) or 0)
    vout = int(usage.get("visible_output_tokens", 0) or 0)
    if vout == 0:
        vout = max(0, comp - rtok)
    cost = float(usage.get("cost_usd", 0.0) or usage.get("cost", 0.0) or 0.0)
    return (unc, ctok, ptok, rtok, vout, cost)

def build_slices(root: pathlib.Path):
    return [
        ("heldout_36", root/"heldout_v2/heldout_36_raw_traces.jsonl", root/"heldout_v2/heldout_36_scored_gpt4o.json", root/"heldout_v2/heldout_36_sealed_key.json", "google/gemini-4-hydrogen", "v2.0", True),
        ("heldout_60", root/"heldout_v2_1/heldout_60_raw_traces.jsonl", root/"heldout_v2_1/heldout_60_scored_gpt4o.json", root/"heldout_v2_1/heldout_60_sealed_key.json", "google/gemini-4-hydrogen", "v2.1", True),
        ("wave2_gemini60", root/"heldout_v2_1_wave2/wave2_gemini60_raw_traces.jsonl", root/"heldout_v2_1_wave2/wave2_gemini60_scored_gpt4o.json", root/"heldout_v2_1_wave2/wave2_gemini60_sealed_key.json", "google/gemini-4-hydrogen", "v2.1", True),
        ("wave2_haiku30_disjoint", root/"heldout_v2_1_wave2/wave2_haiku30_disjoint_raw_traces.jsonl", root/"heldout_v2_1_wave2/wave2_haiku30_disjoint_scored_gpt4o.json", root/"heldout_v2_1_wave2/wave2_haiku30_disjoint_sealed_key.json", "anthropic/claude-haiku-5.5", "v2.1", True),
        ("rep30_haiku_overlap", root/"replication_haiku55/rep30_raw_traces.jsonl", root/"replication_haiku55/rep30_scored_gpt4o.json", root/"heldout_v2_1/heldout_60_sealed_key.json", "anthropic/claude-haiku-5.5", "v2.1", False),
    ]


def summarize_group(label, recs):
    n = len(recs)
    out = {"label": label, "n": n, "arms": {}, "contrasts_acc": {}, "contrasts_eff": {}, "by_category": {}}
    for arm in ("arm_b0", "arm_b1", "arm_a"):
        corr = sum(r["arms"][arm]["correct"] for r in recs)
        out["arms"][arm] = {
            "correct": corr,
            "pct": round(100.0 * corr / n, 2) if n else 0.0,
            "wilson_ci95": wilson(corr, n),
            "mean_uncached_ptok": round(statistics.mean(r["arms"][arm]["uncached_ptok"] for r in recs), 1),
            "mean_cached_ptok": round(statistics.mean(r["arms"][arm]["cached_ptok"] for r in recs), 1),
            "mean_total_ptok": round(statistics.mean(r["arms"][arm]["total_ptok"] for r in recs), 1),
            "mean_reasoning_tok": round(statistics.mean(r["arms"][arm]["reasoning_tok"] for r in recs), 1),
            "mean_visible_out_tok": round(statistics.mean(r["arms"][arm]["visible_out_tok"] for r in recs), 1),
            "mean_tool_calls": round(statistics.mean(r["arms"][arm]["tool_calls"] for r in recs), 2),
            "mean_rounds": round(statistics.mean(r["arms"][arm]["rounds"] for r in recs), 2),
            "mean_wall_s": round(statistics.mean(r["arms"][arm]["wall_s"] for r in recs), 2),
            "median_wall_s": round(statistics.median(r["arms"][arm]["wall_s"] for r in recs), 2),
            "mean_cost_usd": round(statistics.mean(r["arms"][arm]["cost_usd"] for r in recs), 5),
            "total_cost_usd": round(sum(r["arms"][arm]["cost_usd"] for r in recs), 4),
            "zero_tool_count": sum(1 for r in recs if r["arms"][arm]["tool_calls"] == 0),
            "kv_invariant_pct": round(100.0 * sum(1 for r in recs if r["arms"][arm]["kv_cache_invariant"]) / n, 1),
            "error_count": sum(1 for r in recs if r["arms"][arm]["status"] != "ok"),
        }
    # Accuracy contrasts
    pairs = [("B1_vs_B0", "arm_b1", "arm_b0"), ("A_vs_B0", "arm_a", "arm_b0"), ("A_vs_B1", "arm_a", "arm_b1")]
    raw_ps = []
    for cname, a1, a2 in pairs:
        w = sum(1 for r in recs if r["arms"][a1]["correct"] == 1 and r["arms"][a2]["correct"] == 0)
        l = sum(1 for r in recs if r["arms"][a1]["correct"] == 0 and r["arms"][a2]["correct"] == 1)
        p = mcnemar_exact(w, l)
        raw_ps.append(p)
        out["contrasts_acc"][cname] = {
            "wins": w, "losses": l,
            "delta_pp": round(out["arms"][a1]["pct"] - out["arms"][a2]["pct"], 2),
            "mcnemar_p": round(p, 6),
        }
    adj_ps = holm(raw_ps)
    for (cname, _, _), ap in zip(pairs, adj_ps):
        out["contrasts_acc"][cname]["holm_p_3way"] = ap

    # Efficiency contrasts (A vs B1, A vs B0, B1 vs B0) on tool_calls, wall_s, total_ptok, cost_usd
    for cname, a1, a2 in pairs:
        eff = {}
        raw_ep = []
        metrics = ["tool_calls", "wall_s", "total_ptok", "uncached_ptok", "cost_usd"]
        for m in metrics:
            v1 = [r["arms"][a1][m] for r in recs]
            v2 = [r["arms"][a2][m] for r in recs]
            res = wilcoxon_paired(v1, v2)
            m2 = statistics.mean(v2) if v2 else 0.0
            res["pct_change"] = round(100.0 * (statistics.mean(v1) - m2) / m2, 2) if m2 else 0.0
            eff[m] = res
            raw_ep.append(res["p"])
        adj_ep = holm(raw_ep)
        for m, ap in zip(metrics, adj_ep):
            eff[m]["holm_p_5m"] = ap
        out["contrasts_eff"][cname] = eff

    # By category
    cats = defaultdict(list)
    for r in recs:
        cat = "abstention" if r["is_abstention"] else r["question_type"]
        cats[cat].append(r)
    for cat, crecs in sorted(cats.items()):
        cn = len(crecs)
        out["by_category"][cat] = {
            "n": cn,
            "arm_b0": f"{sum(r['arms']['arm_b0']['correct'] for r in crecs)}/{cn} ({100.0*sum(r['arms']['arm_b0']['correct'] for r in crecs)/cn:.1f}%)",
            "arm_b1": f"{sum(r['arms']['arm_b1']['correct'] for r in crecs)}/{cn} ({100.0*sum(r['arms']['arm_b1']['correct'] for r in crecs)/cn:.1f}%)",
            "arm_a":  f"{sum(r['arms']['arm_a']['correct'] for r in crecs)}/{cn} ({100.0*sum(r['arms']['arm_a']['correct'] for r in crecs)/cn:.1f}%)",
        }
    return out


# Native LongMemEval-S (500-item) category weights (Wu et al., ICLR 2025):
# single-session-user=70, single-session-assistant=56, single-session-preference=30,
# knowledge-update=78, temporal-reasoning=133, multi-session=133 (total=500)
NATIVE_W = {
    "single-session-user": 70.0 / 500.0,
    "single-session-assistant": 56.0 / 500.0,
    "single-session-preference": 30.0 / 500.0,
    "knowledge-update": 78.0 / 500.0,
    "temporal-reasoning": 133.0 / 500.0,
    "multi-session": 133.0 / 500.0,
}


def reweight_native(recs):
    by_c = defaultdict(list)
    for r in recs:
        by_c[r["question_type"]].append(r)
    res = {}
    for arm in ("arm_b0", "arm_b1", "arm_a"):
        raw = 100.0 * sum(r["arms"][arm]["correct"] for r in recs) / len(recs)
        rew = 100.0 * sum(NATIVE_W[c] * (sum(r["arms"][arm]["correct"] for r in by_c[c]) / len(by_c[c])) for c in NATIVE_W if by_c[c])
        res[arm] = {"raw_pct": round(raw, 2), "native_reweighted_pct": round(rew, 2)}
    return res


def compute_master_stats(root: pathlib.Path) -> dict:
    slices = build_slices(root)

    # Verify strict zero-overlap across disjoint slices by real LongMemEval question_id
    all_records = {}
    qid_sets = {}
    for name, tpath, spath, kpath, model, ver, is_disjoint in slices:
        traces = load_jsonl(tpath)
        scored = json.loads(spath.read_text())
        # Verify sealed key question_id without reading answer text!
        key_raw = json.loads(kpath.read_text())
        if isinstance(key_raw, list):
            qids = {it.get("eval_item_id"): it.get("raw_question_id") or it.get("question_id") for it in key_raw}
        elif isinstance(key_raw, dict):
            if "items" in key_raw:
                items_k = key_raw["items"]
                if isinstance(items_k, list):
                    qids = {it.get("eval_item_id"): it.get("raw_question_id") or it.get("question_id") for it in items_k}
                else:
                    qids = {k: v.get("raw_question_id") or v.get("question_id") for k, v in items_k.items()}
            else:
                qids = {k: (v.get("raw_question_id") or v.get("question_id") if isinstance(v, dict) else None) for k, v in key_raw.items()}
        else:
            qids = {}

        tmap = {}
        for tr in traces:
            tmap[(tr["eval_item_id"], tr["arm"])] = tr

        recs = []
        slice_qids = set()
        for it in scored["items"]:
            eid = it["eval_item_id"]
            qid = qids.get(eid)
            if qid:
                slice_qids.add(qid)
            row = {
                "slice": name,
                "eval_item_id": eid,
                "question_id": qid,
                "question_type": it.get("question_type", "unknown"),
                "is_abstention": bool(it.get("is_abstention", False)),
                "model": model,
                "ver": ver,
                "arms": {},
            }
            for arm in ("arm_b0", "arm_b1", "arm_a"):
                tr = tmap[(eid, arm)]
                unc, ctok, ptok, rtok, vout, cost = extract_tokens(tr.get("usage", {}))
                row["arms"][arm] = {
                    "correct": int(it["scores"][arm]),
                    "uncached_ptok": unc,
                    "cached_ptok": ctok,
                    "total_ptok": ptok,
                    "reasoning_tok": rtok,
                    "visible_out_tok": vout,
                    "cost_usd": cost,
                    "tool_calls": int(tr.get("tool_call_count", 0) or 0),
                    "rounds": int(tr.get("rounds", 0) or 0),
                    "wall_s": float(tr.get("query_wall_s", 0.0) or 0.0),
                    "priming_fired": bool(tr.get("priming_fired", False)),
                    "kv_cache_invariant": bool(tr.get("kv_cache_invariant", True)),
                    "status": tr.get("status", "ok"),
                }
            recs.append(row)
        all_records[name] = recs
        qid_sets[name] = slice_qids

    disjoint_names = ["heldout_36", "heldout_60", "wave2_gemini60", "wave2_haiku30_disjoint"]
    union_qids = set()
    overlap_report = {}
    for i, n1 in enumerate(disjoint_names):
        union_qids |= qid_sets[n1]
        for n2 in disjoint_names[i+1:]:
            ov = len(qid_sets[n1] & qid_sets[n2])
            overlap_report[f"{n1}_x_{n2}"] = ov

    master = {
        "disjointness_audit": {
            "total_unique_question_ids_across_4_disjoint_slices": len(union_qids),
            "expected_n": sum(len(all_records[n]) for n in disjoint_names),
            "pairwise_overlaps": overlap_report,
        },
        "slices": {},
        "aggregates": {},
    }

    for name in [s[0] for s in slices]:
        master["slices"][name] = summarize_group(name, all_records[name])

    # Aggregates (STRICTLY ZERO-PSEUDOREPLICATION)
    master["aggregates"]["pooled_disjoint_n186"] = summarize_group(
        "Pooled Strictly Disjoint (n=186: h36 + h60 + w2_g60 + w2_h30)",
        all_records["heldout_36"] + all_records["heldout_60"] + all_records["wave2_gemini60"] + all_records["wave2_haiku30_disjoint"]
    )
    master["aggregates"]["gemini_disjoint_n156"] = summarize_group(
        "Gemini-4-Hydrogen Strictly Disjoint (n=156: h36 + h60 + w2_g60)",
        all_records["heldout_36"] + all_records["heldout_60"] + all_records["wave2_gemini60"]
    )
    master["aggregates"]["gemini_v21_disjoint_n120"] = summarize_group(
        "Gemini-4-Hydrogen v2.1 Strictly Disjoint (n=120: h60 + w2_g60)",
        all_records["heldout_60"] + all_records["wave2_gemini60"]
    )
    master["aggregates"]["v21_all_disjoint_n150"] = summarize_group(
        "All v2.1 Strictly Disjoint (n=150: h60 + w2_g60 + w2_h30)",
        all_records["heldout_60"] + all_records["wave2_gemini60"] + all_records["wave2_haiku30_disjoint"]
    )

    rep30_ids = set(json.loads((root / "replication_haiku55/rep30_manifest.json").read_text())["selected_eval_ids"])
    gem_rep30 = [r for r in all_records["heldout_60"] if r["eval_item_id"] in rep30_ids]
    master["matched_denominator_ceilings"] = {
        "rep30_exact_n30_gemini_vs_fullcontext": summarize_group("Gemini on exact rep30 subset (n=30)", gem_rep30),
        "heldout_60_exact_n60_gemini_vs_oracle": master["slices"]["heldout_60"],
    }

    master["native_longmemeval_s_reweighted"] = {
        "weights": NATIVE_W,
        "pooled_disjoint_n186": reweight_native(all_records["heldout_36"] + all_records["heldout_60"] + all_records["wave2_gemini60"] + all_records["wave2_haiku30_disjoint"]),
        "gemini_disjoint_n156": reweight_native(all_records["heldout_36"] + all_records["heldout_60"] + all_records["wave2_gemini60"]),
        "gemini_v21_disjoint_n120": reweight_native(all_records["heldout_60"] + all_records["wave2_gemini60"]),
        "haiku_disjoint_n30": reweight_native(all_records["wave2_haiku30_disjoint"]),
    }
    return master


def main():
    parser = argparse.ArgumentParser(
        description="Compute zero-pseudoreplication v1.0.0 master statistics across LongMemEval slices."
    )
    parser.add_argument(
        "--eval-root",
        type=pathlib.Path,
        default=DEFAULT_EVAL_ROOT,
        help="Root directory containing raw traces, gpt-4o scored JSONs, and sealed keys (default: $BIOFIELD_EVAL_ROOT).",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output JSON path (default: <eval-root>/v100_master_stats.json).",
    )
    args = parser.parse_args()

    master = compute_master_stats(args.eval_root)
    out_path = args.output if args.output is not None else (args.eval_root / "v100_master_stats.json")
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    print("=== DISJOINTNESS AUDIT ===")
    print(json.dumps(master["disjointness_audit"], indent=2))
    print("\n=== SUMMARY TABLE (ALL SLICES & AGGREGATES) ===")
    for grp_type in ("slices", "aggregates"):
        print(f"\n--- {grp_type.upper()} ---")
        for k, d in master[grp_type].items():
            a_b0, a_b1, a_a = d["arms"]["arm_b0"], d["arms"]["arm_b1"], d["arms"]["arm_a"]
            c_b1b0 = d["contrasts_acc"]["B1_vs_B0"]
            c_ab0 = d["contrasts_acc"]["A_vs_B0"]
            c_ab1 = d["contrasts_acc"]["A_vs_B1"]
            e_ab1 = d["contrasts_eff"]["A_vs_B1"]
            print(f"[{k}] n={d['n']}")
            print(f"  Acc: B0={a_b0['correct']}/{d['n']} ({a_b0['pct']}% {a_b0['wilson_ci95']}) | B1={a_b1['correct']}/{d['n']} ({a_b1['pct']}% {a_b1['wilson_ci95']}) | A={a_a['correct']}/{d['n']} ({a_a['pct']}% {a_a['wilson_ci95']})")
            print(f"  McNemar: B1-B0={c_b1b0['delta_pp']:+.2f}pp (+{c_b1b0['wins']}/-{c_b1b0['losses']} p={c_b1b0['mcnemar_p']} holm={c_b1b0['holm_p_3way']}) | A-B0={c_ab0['delta_pp']:+.2f}pp (+{c_ab0['wins']}/-{c_ab0['losses']} p={c_ab0['mcnemar_p']} holm={c_ab0['holm_p_3way']}) | A-B1={c_ab1['delta_pp']:+.2f}pp (+{c_ab1['wins']}/-{c_ab1['losses']} p={c_ab1['mcnemar_p']} holm={c_ab1['holm_p_3way']})")
            print(f"  Tokens (unc/cac/tot/rtok/vout): B0={a_b0['mean_uncached_ptok']:.0f}/{a_b0['mean_cached_ptok']:.0f}/{a_b0['mean_total_ptok']:.0f}/{a_b0['mean_reasoning_tok']:.0f}/{a_b0['mean_visible_out_tok']:.0f} | B1={a_b1['mean_uncached_ptok']:.0f}/{a_b1['mean_cached_ptok']:.0f}/{a_b1['mean_total_ptok']:.0f}/{a_b1['mean_reasoning_tok']:.0f}/{a_b1['mean_visible_out_tok']:.0f} | A={a_a['mean_uncached_ptok']:.0f}/{a_a['mean_cached_ptok']:.0f}/{a_a['mean_total_ptok']:.0f}/{a_a['mean_reasoning_tok']:.0f}/{a_a['mean_visible_out_tok']:.0f}")
            print(f"  Calls/Lat/Cost: B0={a_b0['mean_tool_calls']}/{a_b0['mean_wall_s']}s/${a_b0['mean_cost_usd']:.5f} | B1={a_b1['mean_tool_calls']}/{a_b1['mean_wall_s']}s/${a_b1['mean_cost_usd']:.5f} | A={a_a['mean_tool_calls']}/{a_a['mean_wall_s']}s/${a_a['mean_cost_usd']:.5f}")
            print(f"  Eff A vs B1: calls={e_ab1['tool_calls']['pct_change']:+.2f}% (p={e_ab1['tool_calls']['p']} holm={e_ab1['tool_calls']['holm_p_5m']}) | lat={e_ab1['wall_s']['pct_change']:+.2f}% (p={e_ab1['wall_s']['p']}) | ptok={e_ab1['total_ptok']['pct_change']:+.2f}% (p={e_ab1['total_ptok']['p']}) | cost={e_ab1['cost_usd']['pct_change']:+.2f}% (p={e_ab1['cost_usd']['p']})")


if __name__ == "__main__":
    main()
