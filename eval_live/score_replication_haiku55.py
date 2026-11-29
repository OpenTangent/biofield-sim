#!/usr/bin/env python3
"""Arm-blinded scorer & paired statistical analyzer for the n=30 Second-Vendor Replication (anthropic/claude-haiku-5.5)."""
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
sys.path.insert(0, str(EVAL_ROOT))
import score_confirmatory_v21_heldout60 as s60

REP_DIR = EVAL_ROOT / "replication_haiku55"


def main():
    manifest = json.loads((REP_DIR / "rep30_manifest.json").read_text(encoding="utf-8"))
    selected = set(manifest["selected_eval_ids"])

    sealed_all = json.loads((s60.OUT_DIR / "heldout_60_sealed_key.json").read_text(encoding="utf-8"))
    scrubbed_all = json.loads((s60.OUT_DIR / "heldout_60_scrubbed_inputs.json").read_text(encoding="utf-8"))
    sealed_by_id = {x["eval_item_id"]: x for x in sealed_all if x["eval_item_id"] in selected}
    scrubbed_by_id = {x["eval_item_id"]: x for x in scrubbed_all if x["eval_item_id"] in selected}

    traces = defaultdict(dict)
    for line in (REP_DIR / "rep30_raw_traces.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            traces[rec["eval_item_id"]][rec["arm"]] = rec

    arms_order = ["arm_b0", "arm_b1", "arm_a"]
    sorted_eids = sorted(sealed_by_id.keys())
    for eid in sorted_eids:
        for arm in arms_order:
            assert arm in traces[eid], f"Missing {eid} | {arm}"

    api_key = s60.read_key()
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    rng = random.Random(8820261128)
    jobs = []
    for eid in sorted_eids:
        gold = sealed_by_id[eid]
        shuf = list(arms_order)
        rng.shuffle(shuf)
        for i, arm in enumerate(shuf, start=1):
            jobs.append((eid, arm, f"cand_{i}", s60.build_judge_prompt(gold, traces[eid][arm].get("final_answer", ""))))

    def eval_one(job):
        eid, arm, slot, prompt = job
        resp = client.chat.completions.create(
            model="google/gemini-3.5-flash-lite",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0, max_tokens=220,
        )
        raw = (resp.choices[0].message.content or "").strip()
        cost = 0.0
        if getattr(resp, "usage", None):
            ud = resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else {}
            if isinstance(ud.get("cost"), (int, float)):
                cost = float(ud["cost"])
        clean = raw
        if "```" in clean:
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        clean = clean.strip()
        try:
            p = json.loads(clean)
            sc, reason = int(p.get("score", 0)), str(p.get("reason", ""))
        except Exception:
            sc = 1 if '"score": 1' in raw or '"score":1' in raw else 0
            reason = f"RAW_PARSE: {raw[:160]}"
        return (eid, arm, slot, sc, reason, cost)

    print(f"Running {len(jobs)} arm-blinded judge calls for Haiku 5.5 replication...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(eval_one, jobs))

    judge_cost = sum(r[5] for r in res)
    scores_by_item = defaultdict(dict)
    for eid, arm, slot, sc, reason, _ in res:
        scores_by_item[eid][arm] = {"blinded_slot": slot, "score": sc, "reason": reason}

    arm_stats = {}
    for arm in arms_order:
        rows = [traces[eid][arm] for eid in sorted_eids]
        n = len(rows)
        correct = sum(scores_by_item[eid][arm]["score"] for eid in sorted_eids)
        reg_ids = [eid for eid in sorted_eids if not sealed_by_id[eid]["is_abstention"]]
        abs_ids = [eid for eid in sorted_eids if sealed_by_id[eid]["is_abstention"]]
        by_type = {}
        for qt in sorted({g["question_type"] for g in sealed_by_id.values()}):
            tids = [eid for eid in sorted_eids if sealed_by_id[eid]["question_type"] == qt]
            by_type[qt] = {"correct": sum(scores_by_item[eid][arm]["score"] for eid in tids), "total": len(tids)}
        tools_v = [float(r.get("tool_call_count", 0)) for r in rows]
        ptoks_v = [float((r.get("usage") or {}).get("prompt_tokens", 0)) for r in rows]
        cost_v = [float((r.get("usage") or {}).get("cost_usd", 0.0)) for r in rows]
        wall_v = [float(r.get("query_wall_s", 0.0)) for r in rows]
        arm_stats[arm] = {
            "n": n,
            "ok_count": sum(1 for r in rows if r["status"] == "ok"),
            "correct": correct,
            "accuracy_pct": round(100.0 * correct / n, 2),
            "wilson_ci95_pct": list(s60.wilson_ci(correct, n)),
            "regular_correct": sum(scores_by_item[eid][arm]["score"] for eid in reg_ids),
            "regular_total": len(reg_ids),
            "abs_correct": sum(scores_by_item[eid][arm]["score"] for eid in abs_ids),
            "abs_total": len(abs_ids),
            "by_type": by_type,
            "mean_tools": round(sum(tools_v) / n, 3),
            "zero_tool_count": sum(1 for r in rows if r.get("tool_call_count", 0) == 0),
            "mean_prompt_tokens": round(sum(ptoks_v) / n, 1),
            "mean_cost_usd": round(sum(cost_v) / n, 5),
            "total_cost_usd": round(sum(cost_v), 5),
            "mean_wall_s": round(sum(wall_v) / n, 2),
            "kv_cache_invariant_all": all(r.get("kv_cache_invariant", True) for r in rows),
            "priming_fired_count": sum(1 for r in rows if r.get("priming_fired")),
        }

    def pcmp(hi, lo):
        w, l, t1, t0 = [], [], 0, 0
        for eid in sorted_eids:
            a, b = scores_by_item[eid][hi]["score"], scores_by_item[eid][lo]["score"]
            if a > b: w.append(eid)
            elif b > a: l.append(eid)
            elif a == 1: t1 += 1
            else: t0 += 1
        return {
            "contrast": f"{hi} vs {lo}", "wins": len(w), "losses": len(l),
            "ties_both_correct": t1, "ties_both_wrong": t0,
            "win_ids": w, "loss_ids": l, "mcnemar_exact_p": round(s60.exact_mcnemar_p(len(w), len(l)), 4),
        }

    paired = {"B1_vs_B0": pcmp("arm_b1", "arm_b0"), "A_vs_B1": pcmp("arm_a", "arm_b1"), "A_vs_B0": pcmp("arm_a", "arm_b0")}

    audit_lines = ["# Haiku 5.5 Replication — Verbatim Audit Checklist (n = 30)\n"]
    item_rows = []
    for eid in sorted_eids:
        gold = sealed_by_id[eid]
        sc_map = {a: scores_by_item[eid][a]["score"] for a in arms_order}
        item_rows.append({
            "eval_item_id": eid, "question_type": gold["question_type"], "is_abstention": gold["is_abstention"],
            "scores": sc_map, "tools": {a: traces[eid][a].get("tool_call_count", 0) for a in arms_order},
            "reasons": {a: scores_by_item[eid][a]["reason"] for a in arms_order},
        })
        if len(set(sc_map.values())) > 1 or gold["is_abstention"]:
            audit_lines.append(f"## {eid} ({gold['question_type']}{' [ABS]' if gold['is_abstention'] else ''}) | B0={sc_map['arm_b0']} B1={sc_map['arm_b1']} A={sc_map['arm_a']}")
            audit_lines.append(f"- **Q:** {gold['question']} | **Gold:** {gold['answer']}")
            for a in arms_order:
                t = traces[eid][a]
                ans = (t.get("final_answer", "") or "").replace("\n", " ")[:360]
                audit_lines.append(f"- **{a}** (s={sc_map[a]}, tools={t.get('tool_call_count')}): {ans}")
                audit_lines.append(f"  - *Judge:* {scores_by_item[eid][a]['reason']}")
            audit_lines.append("")

    (REP_DIR / "rep30_audit_checklist.md").write_text("\n".join(audit_lines), encoding="utf-8")
    out = {
        "model_id": manifest["model_id"], "judge_model": "google/gemini-3.5-flash-lite",
        "judge_cost_usd": round(judge_cost, 6), "arm_stats": arm_stats, "paired_contrasts": paired, "items": item_rows,
    }
    (REP_DIR / "rep30_scored_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== HAIKU 5.5 REPLICATION SUMMARY (n=30) ===")
    for arm in arms_order:
        st = arm_stats[arm]
        print(f"  {arm:8s} | Acc={st['correct']:2d}/{st['n']} ({st['accuracy_pct']:5.1f}%) | Tools={st['mean_tools']:.2f} | Toks={st['mean_prompt_tokens']:.0f} | Cost=${st['mean_cost_usd']:.5f}/q | Wall={st['mean_wall_s']:.2f}s")
    for k, v in paired.items():
        print(f"  {k:10s}: +{v['wins']}/-{v['losses']} (p={v['mcnemar_exact_p']})")


if __name__ == "__main__":
    main()
