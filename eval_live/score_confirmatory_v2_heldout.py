#!/usr/bin/env python3
"""
Arm-blinded scorer & paired statistical analyzer for the n=36 Held-Out Confirmatory Benchmark (Morphological Memory v2).
- Grades all 108 responses arm-blinded via google/gemini-3.5-flash-lite (temp=0.0).
- Passes gold_session_excerpts on _abs items to prevent item_10-style false negatives.
- Computes paired exact McNemar / binomial sign-test stats for B1 vs B0 and A vs B1,
  stratified accuracy by question_type, priming hit rate, KV-cache invariance, tool calls, tokens, and actual USD cost.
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
SNAP_SRC = EVAL_ROOT / "code_snapshot_v2/src"
OUT_DIR = EVAL_ROOT / "heldout_v2"
DEX_ENV = Path.home() / ".var/app/com.openamity.OpenAmity/data/agents/fff58493-a52b-4fa4-afbc-151164308b05/.env"

sys.path.insert(0, str(SNAP_SRC))


def read_key() -> str:
    for line in DEX_ENV.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Missing key")


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    """Two-sided exact binomial p-value for McNemar's test on discordant pairs."""
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    k = min(b_wins, a_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def map_item_drawer_to_session(item_scrubbed: dict) -> dict:
    from mempalace.mcp_server import sanitize_content, make_drawer_id_from_content
    dmap = {}
    for sess in item_scrubbed["sessions"]:
        s_num = sess["session_num"]
        s_date = sess["date"]
        blocks = []
        cur_lines, cur_chars = [], 0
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
            parts = [f"[Session {e['session_num']:03d} | {e['date']}]\n{e['text'][:1800]}" for e in excerpts[:2]]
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
    sealed_list = json.loads((OUT_DIR / "heldout_36_sealed_key.json").read_text(encoding="utf-8"))
    scrubbed_list = json.loads((OUT_DIR / "heldout_36_scrubbed_inputs.json").read_text(encoding="utf-8"))
    sealed_by_id = {x["eval_item_id"]: x for x in sealed_list}
    scrubbed_by_id = {x["eval_item_id"]: x for x in scrubbed_list}

    traces = defaultdict(dict)
    for line in (OUT_DIR / "heldout_36_raw_traces.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            traces[rec["eval_item_id"]][rec["arm"]] = rec

    arms_order = ["arm_b0", "arm_b1", "arm_a"]
    api_key = read_key()
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    rng = random.Random(9920261121)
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
            max_tokens=200,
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

    arm_stats = {}
    for arm in arms_order:
        rows = [traces[eid][arm] for eid in sorted(sealed_by_id.keys())]
        n = len(rows)
        correct = sum(scores_by_item[eid][arm]["score"] for eid in sealed_by_id)
        reg_ids = [eid for eid, g in sealed_by_id.items() if not g["is_abstention"]]
        abs_ids = [eid for eid, g in sealed_by_id.items() if g["is_abstention"]]
        reg_corr = sum(scores_by_item[eid][arm]["score"] for eid in reg_ids)
        abs_corr = sum(scores_by_item[eid][arm]["score"] for eid in abs_ids)
        by_type = {}
        for qtype in sorted({g["question_type"] for g in sealed_by_id.values()}):
            t_ids = [eid for eid, g in sealed_by_id.items() if g["question_type"] == qtype]
            by_type[qtype] = {
                "correct": sum(scores_by_item[eid][arm]["score"] for eid in t_ids),
                "total": len(t_ids),
            }
        arm_stats[arm] = {
            "n": n,
            "ok_count": sum(1 for r in rows if r["status"] == "ok"),
            "correct": correct,
            "accuracy_pct": round(100.0 * correct / n, 2),
            "regular_correct": reg_corr,
            "regular_total": len(reg_ids),
            "abs_correct": abs_corr,
            "abs_total": len(abs_ids),
            "by_type": by_type,
            "mean_tools": round(sum(r.get("tool_call_count", 0) for r in rows) / n, 3),
            "zero_tool_count": sum(1 for r in rows if r.get("tool_call_count", 0) == 0),
            "mean_prompt_tokens": round(sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in rows) / n, 1),
            "mean_cost_usd": round(sum((r.get("usage") or {}).get("cost_usd", 0.0) for r in rows) / n, 5),
            "total_cost_usd": round(sum((r.get("usage") or {}).get("cost_usd", 0.0) for r in rows), 5),
            "mean_wall_s": round(sum(r.get("query_wall_s", 0.0) for r in rows) / n, 2),
            "kv_cache_invariant_all": all(r.get("kv_cache_invariant", True) for r in rows),
            "priming_fired_count": sum(1 for r in rows if r.get("priming_fired")),
            "prospective_injected_count": sum(1 for r in rows if r.get("prospective_injected")),
        }

    # Paired comparisons
    def paired_cmp(arm_hi, arm_lo):
        hi_wins, lo_wins, ties_1, ties_0 = [], [], 0, 0
        for eid in sorted(sealed_by_id.keys()):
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
        return {
            "contrast": f"{arm_hi} vs {arm_lo}",
            "wins": len(hi_wins),
            "losses": len(lo_wins),
            "ties_both_correct": ties_1,
            "ties_both_wrong": ties_0,
            "win_ids": hi_wins,
            "loss_ids": lo_wins,
            "mcnemar_exact_p": round(exact_mcnemar_p(len(hi_wins), len(lo_wins)), 4),
        }

    paired = {
        "B1_vs_B0": paired_cmp("arm_b1", "arm_b0"),
        "A_vs_B1": paired_cmp("arm_a", "arm_b1"),
        "A_vs_B0": paired_cmp("arm_a", "arm_b0"),
    }

    # Mechanistic priming hit audit on Arm A
    priming_gold_hits = 0
    priming_fired = 0
    item_rows = []
    for eid in sorted(sealed_by_id.keys()):
        gold = sealed_by_id[eid]
        dmap = map_item_drawer_to_session(scrubbed_by_id[eid])
        gold_sess = set(gold["answer_session_indices_1based"])
        ra = traces[eid]["arm_a"]
        p_sess = sorted({dmap.get(d) for d in ra.get("priming_drawer_ids", []) if d in dmap})
        p_hit = bool(set(p_sess) & gold_sess)
        if ra.get("priming_fired"):
            priming_fired += 1
            if p_hit:
                priming_gold_hits += 1
        item_rows.append({
            "eval_item_id": eid,
            "raw_question_id": gold["raw_question_id"],
            "question_type": gold["question_type"],
            "is_abstention": gold["is_abstention"],
            "gold_sessions": sorted(gold_sess),
            "priming_fired": ra.get("priming_fired", False),
            "priming_sessions": p_sess,
            "priming_hit_gold": p_hit,
            "scores": {a: scores_by_item[eid][a]["score"] for a in arms_order},
            "tools": {a: traces[eid][a].get("tool_call_count", 0) for a in arms_order},
            "reasons": {a: scores_by_item[eid][a]["reason"] for a in arms_order},
        })

    out = {
        "judge_model": "google/gemini-3.5-flash-lite",
        "judge_cost_usd": round(judge_cost, 6),
        "arm_stats": arm_stats,
        "paired_contrasts": paired,
        "arm_a_priming_audit": {
            "fired_count": priming_fired,
            "gold_session_hits": priming_gold_hits,
            "hit_precision_pct": round(100.0 * priming_gold_hits / priming_fired, 1) if priming_fired else 0.0,
        },
        "items": item_rows,
    }
    (OUT_DIR / "heldout_36_scored_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== HELDOUT_36 BLINDED SUMMARY ===")
    for arm in arms_order:
        st = arm_stats[arm]
        print(
            f"  {arm:8s} | Acc={st['correct']:2d}/{st['n']} ({st['accuracy_pct']:5.1f}%) "
            f"[reg={st['regular_correct']}/{st['regular_total']}, abs={st['abs_correct']}/{st['abs_total']}] "
            f"| Tools={st['mean_tools']:.2f} (0-tool={st['zero_tool_count']}) "
            f"| Toks={st['mean_prompt_tokens']:.0f} | Cost=${st['mean_cost_usd']:.4f}/q (${st['total_cost_usd']:.3f} tot) "
            f"| KV_OK={st['kv_cache_invariant_all']}"
        )
    print("\n=== PAIRED CONTRASTS ===")
    for k, v in paired.items():
        print(f"  {k:10s}: +{v['wins']} wins / -{v['losses']} losses (ties 1={v['ties_both_correct']}, 0={v['ties_both_wrong']}) | exact McNemar p={v['mcnemar_exact_p']}")
    print(f"\nArm A Priming Audit: fired={priming_fired}/36, gold_hits={priming_gold_hits}/{priming_fired}")
    print(f"Judge cost: ${judge_cost:.5f}")


if __name__ == "__main__":
    main()
