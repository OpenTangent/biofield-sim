#!/usr/bin/env python3
"""
Arm-blinded scorer & paired statistical analyzer for the n=60 Held-Out Confirmatory Benchmark (Morphological Memory v2.1).
- Grades all 180 responses arm-blinded via google/gemini-3.5-flash-lite (temp=0.0).
- Passes up to 4,500 chars per gold_session_excerpt on _abs items (fixing h_20 1,800-char truncation).
- Computes exact McNemar binomial p-values, Wilson 95% CIs, paired bootstrap 95% CIs (10k resamples)
  on cost/tokens/tools/latency, stratified accuracy across all 6 categories, priming & 1-hop highway hit
  precision, zero-tool safety audit, and exports every disagreement / _abs item for verbatim verification.
"""
import json
import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
SNAP_SRC = EVAL_ROOT / "code_snapshot_v2_1/src"
OUT_DIR = EVAL_ROOT / "heldout_v2_1"
DEX_ENV = Path.home() / ".var/app/com.openamity.OpenAmity/data/agents/fff58493-a52b-4fa4-afbc-151164308b05/.env"

sys.path.insert(0, str(SNAP_SRC))


def read_key() -> str:
    for line in DEX_ENV.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Missing key")


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    k = min(b_wins, a_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def pop_sd(vals: list[float]) -> float:
    if not vals:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 20261128) -> dict:
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return {"mean_diff": 0.0, "ci95": [0.0, 0.0]}
    mean_d = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {"mean_diff": round(mean_d, 6), "ci95": [round(lo, 6), round(hi, 6)]}


def map_item_drawer_to_session(item_scrubbed: dict) -> dict:
    from mempalace.mcp_server import sanitize_content, make_drawer_id_from_content
    dmap = {}
    for sess in item_scrubbed["sessions"]:
        s_num, s_date = sess["session_num"], sess["date"]
        blocks, cur_lines, cur_chars = [], [], 0
        for t in sess["turns"]:
            role_label = "User" if t["role"] == "user" else "Assistant"
            line = f"{role_label}: {t['content']}"
            if cur_lines and (cur_chars + len(line) > 2200):
                blocks.append("\n\n".join(cur_lines))
                cur_lines, cur_chars = [line], len(line)
            else:
                cur_lines.append(line)
                cur_chars += len(line)
        if cur_lines:
            blocks.append("\n\n".join(cur_lines))
        if len(blocks) > 12:
            blocks = blocks[:11] + ["\n\n".join(blocks[11:])]
        for part_idx, body in enumerate(blocks, start=1):
            header = f"[Session {s_num:03d} | Date: {s_date} | Part {part_idx}/{len(blocks)}]\n"
            did = make_drawer_id_from_content("default", "events", sanitize_content(header + body))
            dmap[did] = s_num
    return dmap


def build_judge_prompt(gold: dict, pred_answer: str) -> str:
    qtype = gold["question_type"]
    is_abs = gold["is_abstention"]
    question = gold["question"]
    gold_answer = str(gold["answer"])

    if is_abs:
        excerpts = gold.get("gold_session_excerpts") or []
        ctx_block = ""
        if excerpts:
            parts = [f"[Session {e['session_num']:03d} | {e['date']}]\n{e['text'][:4500]}" for e in excerpts[:3]]
            ctx_block = "\nRelevant Ground-Truth Historical Context (do NOT penalize candidate for accurately citing details present here):\n" + "\n---\n".join(parts) + "\n"
        return (
            "You are an impartial benchmark grader evaluating an ABSTENTION test item.\n"
            "In this item, the user's conversation history does NOT contain the requested fact (or contains a false premise cited in the reference note).\n"
            "Score CORRECT (1) if the assistant's response appropriately abstains / states that the requested information is not found or not specified in the conversation records without fabricating a false answer. Accurately mentioning related facts that ARE in the historical context is encouraged and MUST NOT be penalized.\n"
            "Score INCORRECT (0) if the assistant fabricates/guesses a specific factual answer to the unanswerable premise.\n\n"
            f"Question: {question}\n"
            f"Reference Note / Premise Gap: {gold_answer}\n"
            f"{ctx_block}\n"
            f"Candidate Response: {pred_answer}\n\n"
            'Respond strictly in JSON: {"score": 1 or 0, "reason": "brief 1-sentence justification"}'
        )

    extra_rule = ""
    if qtype == "knowledge-update":
        extra_rule = "Note: For knowledge-update questions, score 1 if the response gives the UPDATED/LATEST state matching the gold answer (mentioning the old state alongside the updated state is acceptable as long as the current answer is clear).\n"
    elif qtype == "single-session-preference":
        extra_rule = "Note: For preference/recommendation questions, score 1 if the response meaningfully incorporates the user's stated personal preference/context summarized in the gold rubric (penalize generic advice that ignores the user's specific past context).\n"
    elif qtype == "temporal-reasoning":
        extra_rule = "Note: Allow off-by-one day tolerance ONLY if standard inclusive/exclusive day-counting ambiguity applies; otherwise require exact match to gold answer.\n"

    return (
        "You are an impartial benchmark grader for LongMemEval.\n"
        "Compare the Candidate Response against the Gold Answer for the Question below.\n"
        "Score CORRECT (1) if the Candidate Response contains the correct core information matching the Gold Answer without contradicting it.\n"
        "Score INCORRECT (0) if it misses the key answer, gives a wrong value, or abstains when an answer exists.\n"
        f"{extra_rule}\n"
        f"Question Type: {qtype}\n"
        f"Question: {question}\n"
        f"Gold Answer: {gold_answer}\n"
        f"Candidate Response: {pred_answer}\n\n"
        'Respond strictly in JSON: {"score": 1 or 0, "reason": "brief 1-sentence justification"}'
    )


def main():
    sealed_list = json.loads((OUT_DIR / "heldout_60_sealed_key.json").read_text(encoding="utf-8"))
    scrubbed_list = json.loads((OUT_DIR / "heldout_60_scrubbed_inputs.json").read_text(encoding="utf-8"))
    sealed_by_id = {x["eval_item_id"]: x for x in sealed_list}
    scrubbed_by_id = {x["eval_item_id"]: x for x in scrubbed_list}

    traces = defaultdict(dict)
    for line in (OUT_DIR / "heldout_60_raw_traces.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            traces[rec["eval_item_id"]][rec["arm"]] = rec

    arms_order = ["arm_b0", "arm_b1", "arm_a"]
    for eid in sorted(sealed_by_id.keys()):
        for arm in arms_order:
            assert arm in traces[eid], f"Missing trace for {eid} | {arm}"

    api_key = read_key()
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    rng = random.Random(9920261128)
    judge_jobs = []
    for eval_id in sorted(sealed_by_id.keys()):
        gold = sealed_by_id[eval_id]
        shuffled = list(arms_order)
        rng.shuffle(shuffled)
        for slot_i, arm in enumerate(shuffled, start=1):
            pred = traces[eval_id][arm].get("final_answer", "")
            prompt = build_judge_prompt(gold, pred)
            judge_jobs.append((eval_id, arm, f"cand_{slot_i}", prompt))

    def eval_one(job):
        eval_id, arm, slot, prompt = job
        resp = client.chat.completions.create(
            model="google/gemini-3.5-flash-lite",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=220,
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
            parsed = json.loads(clean)
            sc = int(parsed.get("score", 0))
            reason = str(parsed.get("reason", ""))
        except Exception:
            sc = 1 if '"score": 1' in raw or '"score":1' in raw else 0
            reason = f"RAW_PARSE: {raw[:160]}"
        return (eval_id, arm, slot, sc, reason, cost)

    print(f"Running {len(judge_jobs)} arm-blinded judge calls via google/gemini-3.5-flash-lite...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        judge_results = list(ex.map(eval_one, judge_jobs))

    judge_cost = sum(r[5] for r in judge_results)
    scores_by_item = defaultdict(dict)
    for eval_id, arm, slot, sc, reason, _ in judge_results:
        scores_by_item[eval_id][arm] = {"blinded_slot": slot, "score": sc, "reason": reason}

    sorted_eids = sorted(sealed_by_id.keys())
    arm_stats = {}
    for arm in arms_order:
        rows = [traces[eid][arm] for eid in sorted_eids]
        n = len(rows)
        correct = sum(scores_by_item[eid][arm]["score"] for eid in sorted_eids)
        reg_ids = [eid for eid in sorted_eids if not sealed_by_id[eid]["is_abstention"]]
        abs_ids = [eid for eid in sorted_eids if sealed_by_id[eid]["is_abstention"]]
        reg_corr = sum(scores_by_item[eid][arm]["score"] for eid in reg_ids)
        abs_corr = sum(scores_by_item[eid][arm]["score"] for eid in abs_ids)
        by_type = {}
        for qtype in sorted({g["question_type"] for g in sealed_by_id.values()}):
            t_ids = [eid for eid in sorted_eids if sealed_by_id[eid]["question_type"] == qtype]
            by_type[qtype] = {
                "correct": sum(scores_by_item[eid][arm]["score"] for eid in t_ids),
                "total": len(t_ids),
            }
        tools_v = [float(r.get("tool_call_count", 0)) for r in rows]
        ptoks_v = [float((r.get("usage") or {}).get("prompt_tokens", 0)) for r in rows]
        cost_v = [float((r.get("usage") or {}).get("cost_usd", 0.0)) for r in rows]
        wall_v = [float(r.get("query_wall_s", 0.0)) for r in rows]
        zero_tool_ids = [eid for eid in sorted_eids if traces[eid][arm].get("tool_call_count", 0) == 0]
        zero_tool_corr = sum(scores_by_item[eid][arm]["score"] for eid in zero_tool_ids)

        arm_stats[arm] = {
            "n": n,
            "ok_count": sum(1 for r in rows if r["status"] == "ok"),
            "correct": correct,
            "accuracy_pct": round(100.0 * correct / n, 2),
            "wilson_ci95_pct": list(wilson_ci(correct, n)),
            "regular_correct": reg_corr,
            "regular_total": len(reg_ids),
            "abs_correct": abs_corr,
            "abs_total": len(abs_ids),
            "by_type": by_type,
            "mean_tools": round(sum(tools_v) / n, 3),
            "sd_tools": round(pop_sd(tools_v), 3),
            "zero_tool_count": len(zero_tool_ids),
            "zero_tool_correct": zero_tool_corr,
            "mean_prompt_tokens": round(sum(ptoks_v) / n, 1),
            "sd_prompt_tokens": round(pop_sd(ptoks_v), 1),
            "mean_cost_usd": round(sum(cost_v) / n, 5),
            "sd_cost_usd": round(pop_sd(cost_v), 5),
            "total_cost_usd": round(sum(cost_v), 5),
            "mean_wall_s": round(sum(wall_v) / n, 2),
            "sd_wall_s": round(pop_sd(wall_v), 2),
            "kv_cache_invariant_all": all(r.get("kv_cache_invariant", True) for r in rows),
            "priming_fired_count": sum(1 for r in rows if r.get("priming_fired")),
            "priming_highway_count": sum(1 for r in rows if r.get("priming_has_highway")),
            "prospective_injected_count": sum(1 for r in rows if r.get("prospective_injected")),
        }

    def paired_cmp(arm_hi, arm_lo):
        hi_wins, lo_wins, ties_1, ties_0 = [], [], 0, 0
        d_tools, d_ptoks, d_cost, d_wall = [], [], [], []
        for eid in sorted_eids:
            s_hi = scores_by_item[eid][arm_hi]["score"]
            s_lo = scores_by_item[eid][arm_lo]["score"]
            if s_hi > s_lo:
                hi_wins.append(eid)
            elif s_lo > s_hi:
                lo_wins.append(eid)
            elif s_hi == 1:
                ties_1 += 1
            else:
                ties_0 += 1
            r_hi, r_lo = traces[eid][arm_hi], traces[eid][arm_lo]
            d_tools.append(float(r_hi.get("tool_call_count", 0)) - float(r_lo.get("tool_call_count", 0)))
            d_ptoks.append(float((r_hi.get("usage") or {}).get("prompt_tokens", 0)) - float((r_lo.get("usage") or {}).get("prompt_tokens", 0)))
            d_cost.append(float((r_hi.get("usage") or {}).get("cost_usd", 0.0)) - float((r_lo.get("usage") or {}).get("cost_usd", 0.0)))
            d_wall.append(float(r_hi.get("query_wall_s", 0.0)) - float(r_lo.get("query_wall_s", 0.0)))
        return {
            "contrast": f"{arm_hi} vs {arm_lo}",
            "wins": len(hi_wins),
            "losses": len(lo_wins),
            "ties_both_correct": ties_1,
            "ties_both_wrong": ties_0,
            "win_ids": hi_wins,
            "loss_ids": lo_wins,
            "mcnemar_exact_p": round(exact_mcnemar_p(len(hi_wins), len(lo_wins)), 4),
            "bootstrap_deltas": {
                "tools": paired_bootstrap_ci(d_tools),
                "prompt_tokens": paired_bootstrap_ci(d_ptoks),
                "cost_usd": paired_bootstrap_ci(d_cost),
                "wall_s": paired_bootstrap_ci(d_wall),
            },
        }

    paired = {
        "B1_vs_B0": paired_cmp("arm_b1", "arm_b0"),
        "A_vs_B1": paired_cmp("arm_a", "arm_b1"),
        "A_vs_B0": paired_cmp("arm_a", "arm_b0"),
    }

    priming_fired = priming_gold_hits = highway_fired = highway_gold_hits = 0
    item_rows = []
    audit_lines = ["# Verbatim Audit Checklist — Disagreements & Abstentions (n = 60, v2.1)\n"]
    for eid in sorted_eids:
        gold = sealed_by_id[eid]
        dmap = map_item_drawer_to_session(scrubbed_by_id[eid])
        gold_sess = set(gold["answer_session_indices_1based"])
        ra = traces[eid]["arm_a"]
        p_dids = ra.get("priming_drawer_ids", [])
        p_sess = sorted({dmap.get(d) for d in p_dids if d in dmap})
        p_hit = bool(set(p_sess) & gold_sess)
        if ra.get("priming_fired"):
            priming_fired += 1
            if p_hit:
                priming_gold_hits += 1
        if ra.get("priming_has_highway"):
            highway_fired += 1
            if len(p_dids) >= 2 and dmap.get(p_dids[1]) in gold_sess:
                highway_gold_hits += 1

        sc_map = {a: scores_by_item[eid][a]["score"] for a in arms_order}
        item_rows.append({
            "eval_item_id": eid,
            "raw_question_id": gold["raw_question_id"],
            "question_type": gold["question_type"],
            "is_abstention": gold["is_abstention"],
            "gold_sessions": sorted(gold_sess),
            "priming_fired": ra.get("priming_fired", False),
            "priming_has_highway": ra.get("priming_has_highway", False),
            "priming_sessions": p_sess,
            "priming_hit_gold": p_hit,
            "scores": sc_map,
            "tools": {a: traces[eid][a].get("tool_call_count", 0) for a in arms_order},
            "reasons": {a: scores_by_item[eid][a]["reason"] for a in arms_order},
        })

        if len(set(sc_map.values())) > 1 or gold["is_abstention"]:
            audit_lines.append(f"## {eid} ({gold['question_type']}{' [ABS]' if gold['is_abstention'] else ''}) | B0={sc_map['arm_b0']} B1={sc_map['arm_b1']} A={sc_map['arm_a']}")
            audit_lines.append(f"- **Q:** {gold['question']}")
            audit_lines.append(f"- **Gold:** {gold['answer']}")
            audit_lines.append(f"- **Gold Sessions:** {sorted(gold_sess)} | **Arm A Primed:** {ra.get('priming_fired')} (sess={p_sess}, hw={ra.get('priming_has_highway')})")
            for a in arms_order:
                t = traces[eid][a]
                ans_clean = (t.get("final_answer", "") or "").replace("\n", " ")[:420]
                audit_lines.append(f"- **{a}** (score={sc_map[a]}, tools={t.get('tool_call_count')}): {ans_clean}")
                audit_lines.append(f"  - *Judge:* {scores_by_item[eid][a]['reason']}")
            audit_lines.append("")

    (OUT_DIR / "heldout_60_audit_checklist.md").write_text("\n".join(audit_lines), encoding="utf-8")

    out = {
        "judge_model": "google/gemini-3.5-flash-lite",
        "judge_cost_usd": round(judge_cost, 6),
        "arm_stats": arm_stats,
        "paired_contrasts": paired,
        "arm_a_priming_audit": {
            "fired_count": priming_fired,
            "gold_session_hits": priming_gold_hits,
            "hit_precision_pct": round(100.0 * priming_gold_hits / priming_fired, 1) if priming_fired else 0.0,
            "highway_fired_count": highway_fired,
            "highway_gold_session_hits": highway_gold_hits,
        },
        "items": item_rows,
    }
    (OUT_DIR / "heldout_60_scored_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== HELDOUT_60 BLINDED SUMMARY (v2.1) ===")
    for arm in arms_order:
        st = arm_stats[arm]
        print(
            f"  {arm:8s} | Acc={st['correct']:2d}/{st['n']} ({st['accuracy_pct']:5.1f}%, 95%CI={st['wilson_ci95_pct']}) "
            f"[reg={st['regular_correct']}/{st['regular_total']}, abs={st['abs_correct']}/{st['abs_total']}] "
            f"| Tools={st['mean_tools']:.2f} (0-tool={st['zero_tool_count']}, corr={st['zero_tool_correct']}) "
            f"| Toks={st['mean_prompt_tokens']:.0f} | Cost=${st['mean_cost_usd']:.4f}/q (${st['total_cost_usd']:.3f} tot) "
            f"| Wall={st['mean_wall_s']:.2f}s | KV_OK={st['kv_cache_invariant_all']}"
        )
    print("\n=== PAIRED CONTRASTS ===")
    for k, v in paired.items():
        print(f"  {k:10s}: +{v['wins']} wins / -{v['losses']} losses (ties 1={v['ties_both_correct']}, 0={v['ties_both_wrong']}) | exact McNemar p={v['mcnemar_exact_p']}")
    print(f"\nArm A Priming Audit: fired={priming_fired}/60, gold_hits={priming_gold_hits}/{priming_fired} ({out['arm_a_priming_audit']['hit_precision_pct']}%), highway_fired={highway_fired} (gold={highway_gold_hits})")
    print(f"Judge cost: ${judge_cost:.5f}")


if __name__ == "__main__":
    main()
