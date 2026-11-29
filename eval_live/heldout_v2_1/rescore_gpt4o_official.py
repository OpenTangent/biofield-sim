#!/usr/bin/env python3
"""
Sub-task 4B: Re-score ALL 180 heldout_60 (Gemini) + 90 rep30 (Haiku) trials with the official
LongMemEval judge `openai/gpt-4o-2024-08-06` (temp=0.0, strictly arm-blinded, zero manual overrides).
Computes exact inter-judge agreement & Cohen's kappa against prior `google/gemini-3.5-flash-lite`
scores across ALL 270 trials (including every concordant item).
"""
import json, math, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
sys.path.insert(0, str(EVAL_ROOT))
import score_confirmatory_v21_heldout60 as s60

JUDGE_MODEL = "openai/gpt-4o-2024-08-06"
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=s60.read_key())


def cohens_kappa(y1: list[int], y2: list[int]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    p1_1 = sum(y1) / n
    p2_1 = sum(y2) / n
    pe = p1_1 * p2_1 + (1 - p1_1) * (1 - p2_1)
    return 1.0 if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def grade_one(gold: dict, pred: str) -> tuple[int, str, float]:
    prompt = s60.build_judge_prompt(gold, pred)
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    txt = resp.choices[0].message.content or "{}"
    d = json.loads(txt)
    sc = 1 if int(d.get("score", 0)) == 1 else 0
    reason = str(d.get("reason", ""))
    cost = 0.0
    u = getattr(resp, "usage", None)
    if u is not None:
        ud = u.model_dump() if hasattr(u, "model_dump") else {}
        cost = float(ud.get("cost") or 0.0)
        if cost == 0.0:
            cost = (int(ud.get("prompt_tokens") or 0) * 2.5 + int(ud.get("completion_tokens") or 0) * 10.0) / 1e6
    return sc, reason, cost


def run_slice(name: str, traces_path: Path, sealed_path: Path, prior_scored_path: Path, out_path: Path):
    sealed = {x["eval_item_id"]: x for x in json.loads(sealed_path.read_text())}
    prior = {x["eval_item_id"]: x["scores"] for x in json.loads(prior_scored_path.read_text())["items"]}
    # Load latest ok trace per (eval_item_id, arm)
    traces = {}
    for line in traces_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") == "ok":
                traces[(r["eval_item_id"], r["arm"])] = r

    jobs = sorted(traces.keys())
    print(f"[{name}] Grading {len(jobs)} trials with {JUDGE_MODEL}...", flush=True)

    def _work(key):
        eid, arm = key
        sc, reason, cost = grade_one(sealed[eid], traces[key]["final_answer"])
        return eid, arm, sc, reason, cost

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_work, jobs))

    scores_by_item = {}
    reasons_by_item = {}
    total_cost = 0.0
    for eid, arm, sc, reason, cost in results:
        scores_by_item.setdefault(eid, {})[arm] = sc
        reasons_by_item.setdefault(eid, {})[arm] = reason
        total_cost += cost

    # Compare with prior gemini-3.5-flash-lite scores
    y_old, y_new = [], []
    diffs = []
    concordant_diffs = []
    for eid in sorted(scores_by_item):
        is_conc_old = len(set(prior[eid].values())) == 1
        for arm in ("arm_b0", "arm_b1", "arm_a"):
            o = prior[eid][arm]
            n = scores_by_item[eid][arm]
            y_old.append(o)
            y_new.append(n)
            if o != n:
                rec = {"eval_item_id": eid, "arm": arm, "qtype": sealed[eid]["question_type"], "old_flash_lite": o, "new_gpt4o": n, "concordant_old": is_conc_old, "reason_gpt4o": reasons_by_item[eid][arm]}
                diffs.append(rec)
                if is_conc_old:
                    concordant_diffs.append(rec)

    agree = sum(1 for a, b in zip(y_old, y_new) if a == b)
    kappa = cohens_kappa(y_old, y_new)
    arm_totals = {arm: sum(scores_by_item[eid][arm] for eid in scores_by_item) for arm in ("arm_b0", "arm_b1", "arm_a")}
    n_items = len(scores_by_item)

    def contrast(a1, a2):
        w1 = sum(1 for eid in scores_by_item if scores_by_item[eid][a1] == 1 and scores_by_item[eid][a2] == 0)
        w2 = sum(1 for eid in scores_by_item if scores_by_item[eid][a1] == 0 and scores_by_item[eid][a2] == 1)
        return {"wins": w1, "losses": w2, "mcnemar_p": round(s60.exact_mcnemar_p(w2, w1), 6)}

    out = {
        "slice": name,
        "judge_model": JUDGE_MODEL,
        "n_items": n_items,
        "n_trials": len(jobs),
        "judge_cost_usd": round(total_cost, 6),
        "arm_accuracy": {arm: {"correct": arm_totals[arm], "pct": round(100.0 * arm_totals[arm] / n_items, 2), "wilson_ci95": list(s60.wilson_ci(arm_totals[arm], n_items))} for arm in ("arm_b0", "arm_b1", "arm_a")},
        "paired_contrasts": {
            "B1_vs_B0": contrast("arm_b1", "arm_b0"),
            "A_vs_B0": contrast("arm_a", "arm_b0"),
            "A_vs_B1": contrast("arm_a", "arm_b1"),
        },
        "inter_judge_vs_flash_lite": {
            "agreement_count": agree,
            "total": len(y_old),
            "agreement_pct": round(100.0 * agree / len(y_old), 2),
            "cohens_kappa": round(kappa, 4),
            "total_discrepancies": len(diffs),
            "concordant_item_discrepancies": len(concordant_diffs),
            "discrepancies": diffs,
        },
        "items": [
            {"eval_item_id": eid, "question_type": sealed[eid]["question_type"], "is_abstention": sealed[eid]["is_abstention"], "scores": scores_by_item[eid], "reasons": reasons_by_item[eid]}
            for eid in sorted(scores_by_item)
        ],
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[{name}] DONE cost=${total_cost:.4f} | acc={arm_totals}/{n_items} | agree={agree}/{len(y_old)} ({out['inter_judge_vs_flash_lite']['agreement_pct']}%) kappa={kappa:.4f} | conc_diffs={len(concordant_diffs)}")
    print("  Contrasts:", out["paired_contrasts"])
    for d in diffs:
        print("  DIFF:", d["eval_item_id"], d["arm"], f"old={d['old_flash_lite']}->new={d['new_gpt4o']}", f"conc={d['concordant_old']}", "|", d["reason_gpt4o"][:110])


if __name__ == "__main__":
    run_slice(
        "heldout_60_gemini",
        EVAL_ROOT / "heldout_v2_1/heldout_60_raw_traces.jsonl",
        EVAL_ROOT / "heldout_v2_1/heldout_60_sealed_key.json",
        EVAL_ROOT / "heldout_v2_1/heldout_60_scored_results.json",
        EVAL_ROOT / "heldout_v2_1/heldout_60_scored_gpt4o.json",
    )
    run_slice(
        "rep30_haiku55",
        EVAL_ROOT / "replication_haiku55/rep30_raw_traces.jsonl",
        EVAL_ROOT / "heldout_v2_1/heldout_60_sealed_key.json",
        EVAL_ROOT / "replication_haiku55/rep30_scored_results.json",
        EVAL_ROOT / "replication_haiku55/rep30_scored_gpt4o.json",
    )
