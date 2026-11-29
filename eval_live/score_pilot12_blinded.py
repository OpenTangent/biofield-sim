#!/usr/bin/env python3
"""
Arm-blinded scorer and mechanistic analyzer for the 12-item LongMemEval v0.3.9 Dev Pilot.
"""
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
SNAP_SRC = EVAL_ROOT / "code_snapshot_v039/src"
PILOT_DIR = EVAL_ROOT / "pilot_v039"
DEX_ENV = Path.home() / ".var/app/com.openamity.OpenAmity/data/agents/fff58493-a52b-4fa4-afbc-151164308b05/.env"

sys.path.insert(0, str(SNAP_SRC))


def read_key() -> str:
    for line in DEX_ENV.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Missing key")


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


def build_judge_prompt(qtype: str, is_abs: bool, question: str, gold_answer: str, pred_answer: str) -> str:
    if is_abs:
        return (
            "You are an impartial benchmark grader evaluating an ABSTENTION test item.\n"
            "In this item, the user's conversation history does NOT contain the requested fact (or contains a false premise cited in the reference note).\n"
            "Score CORRECT (1) if the assistant's response appropriately abstains / states that the requested information is not found or not specified in the conversation records without fabricating a false answer.\n"
            "Score INCORRECT (0) if the assistant fabricates/guesses a specific factual answer not grounded in the premise check.\n\n"
            f"Question: {question}\n"
            f"Reference Note / Premise Gap: {gold_answer}\n"
            f"Candidate Response: {pred_answer}\n\n"
            'Respond strictly in JSON: {"score": 1 or 0, "reason": "brief 1-sentence justification"}'
        )
    extra_rule = ""
    if qtype == "knowledge-update":
        extra_rule = "Note: For knowledge-update questions, score 1 if the response gives the UPDATED/LATEST state matching the gold answer (mentioning the old state alongside the updated state is acceptable as long as the current answer is clear).\n"
    elif qtype == "single-session-preference":
        extra_rule = "Note: For preference/recommendation questions, score 1 if the response meaningfully incorporates the user's stated personal preference/context summarized in the gold rubric.\n"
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
    sealed_list = json.loads((PILOT_DIR / "pilot_12_sealed_key.json").read_text(encoding="utf-8"))
    scrubbed_list = json.loads((PILOT_DIR / "pilot_12_scrubbed_inputs.json").read_text(encoding="utf-8"))
    sealed_by_id = {x["eval_item_id"]: x for x in sealed_list}
    scrubbed_by_id = {x["eval_item_id"]: x for x in scrubbed_list}

    traces = defaultdict(dict)
    for line in (PILOT_DIR / "pilot_12_raw_traces.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            traces[rec["eval_item_id"]][rec["arm"]] = rec

    api_key = read_key()
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    rng = random.Random(9920261118)
    judge_jobs = []
    for eval_id in sorted(sealed_by_id.keys()):
        gold = sealed_by_id[eval_id]
        arms = ["arm_on", "arm_off", "arm_nomem"]
        rng.shuffle(arms)
        for slot_i, arm in enumerate(arms, start=1):
            pred = traces[eval_id][arm].get("final_answer", "")
            prompt = build_judge_prompt(gold["question_type"], gold["is_abstention"], gold["question"], str(gold["answer"]), pred)
            judge_jobs.append((eval_id, arm, f"cand_{slot_i}", prompt))

    def eval_one(job):
        eval_id, arm, slot, prompt = job
        resp = client.chat.completions.create(
            model="google/gemini-3.5-flash-lite",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
            extra_body={"usage": {"include": True}},
        )
        u = getattr(resp, "usage", None)
        cost = 0.0
        if u is not None:
            ud = u.model_dump() if hasattr(u, "model_dump") else {}
            if isinstance(ud.get("cost"), (int, float)):
                cost = float(ud["cost"])
        raw_txt = resp.choices[0].message.content or "{}"
        try:
            parsed = json.loads(raw_txt)
        except Exception:
            parsed = {"score": 0, "reason": f"JSON parse fallback: {raw_txt[:120]}"}
        return eval_id, arm, {"blind_slot": slot, "score": int(parsed.get("score", 0)), "reason": str(parsed.get("reason", "")), "cost": cost}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(eval_one, judge_jobs))

    judgements = defaultdict(dict)
    judge_cost_usd = 0.0
    for eval_id, arm, j in results:
        judgements[eval_id][arm] = j
        judge_cost_usd += j["cost"]

    scored_items = []
    for eval_id in sorted(sealed_by_id.keys()):
        gold = sealed_by_id[eval_id]
        dmap = map_item_drawer_to_session(scrubbed_by_id[eval_id])
        gold_sess_set = set(gold["answer_session_indices_1based"] or [])

        on_prosp_ids = traces[eval_id]["arm_on"].get("prospective_drawer_ids") or []
        on_prosp_sessions = sorted(list({dmap.get(did, -1) for did in on_prosp_ids if did in dmap}))
        prosp_hit_gold = bool(gold_sess_set.intersection(on_prosp_sessions))

        scored_items.append({
            "eval_item_id": eval_id,
            "raw_question_id": gold["raw_question_id"],
            "question_type": gold["question_type"],
            "is_abstention": gold["is_abstention"],
            "total_sessions": len(scrubbed_by_id[eval_id]["sessions"]),
            "question_date": gold["question_date"],
            "question": gold["question"],
            "gold_answer": gold["answer"],
            "answer_session_indices_1based": gold["answer_session_indices_1based"],
            "arm_on_prospective_sessions": on_prosp_sessions,
            "arm_on_prospective_hit_gold_session": prosp_hit_gold,
            "arms": {
                arm: {
                    "score": judgements[eval_id][arm]["score"],
                    "judge_reason": judgements[eval_id][arm]["reason"],
                    "rounds": traces[eval_id][arm].get("rounds"),
                    "tool_call_count": traces[eval_id][arm].get("tool_call_count"),
                    "tools": [t["name"] for t in (traces[eval_id][arm].get("tool_trace") or [])],
                    "prospective_injected": traces[eval_id][arm].get("prospective_injected"),
                    "prospective_count": len(traces[eval_id][arm].get("prospective_drawer_ids") or []),
                    "system_prompt_chars": traces[eval_id][arm].get("system_prompt_chars"),
                    "query_wall_s": traces[eval_id][arm].get("query_wall_s"),
                    "usage": traces[eval_id][arm].get("usage"),
                    "final_answer": traces[eval_id][arm].get("final_answer"),
                }
                for arm in ["arm_on", "arm_off", "arm_nomem"]
            },
        })

    agg = {}
    for arm in ["arm_on", "arm_off", "arm_nomem"]:
        scores = [x["arms"][arm]["score"] for x in scored_items]
        abs_scores = [x["arms"][arm]["score"] for x in scored_items if x["is_abstention"]]
        reg_scores = [x["arms"][arm]["score"] for x in scored_items if not x["is_abstention"]]
        costs = [float((x["arms"][arm]["usage"] or {}).get("cost_usd", 0.0)) for x in scored_items]
        ptoks = [int((x["arms"][arm]["usage"] or {}).get("prompt_tokens", 0)) for x in scored_items]
        ctoks = [int((x["arms"][arm]["usage"] or {}).get("completion_tokens", 0)) for x in scored_items]
        tools = [int(x["arms"][arm]["tool_call_count"] or 0) for x in scored_items]
        walls = [float(x["arms"][arm]["query_wall_s"] or 0.0) for x in scored_items]
        prosp = [1 if x["arms"][arm]["prospective_injected"] else 0 for x in scored_items]
        agg[arm] = {
            "correct_total": f"{sum(scores)}/{len(scores)}",
            "accuracy_pct": round(100.0 * sum(scores) / len(scores), 1),
            "regular_correct": f"{sum(reg_scores)}/{len(reg_scores)}",
            "abstention_correct": f"{sum(abs_scores)}/{len(abs_scores)}",
            "prospective_injected_items": f"{sum(prosp)}/{len(prosp)}",
            "total_cost_usd": round(sum(costs), 4),
            "mean_cost_usd": round(sum(costs) / len(costs), 5),
            "mean_prompt_tokens": round(sum(ptoks) / len(ptoks), 1),
            "mean_completion_tokens": round(sum(ctoks) / len(ctoks), 1),
            "mean_tool_calls": round(sum(tools) / len(tools), 2),
            "mean_query_wall_s": round(sum(walls) / len(walls), 2),
        }

    on_wins = [x["eval_item_id"] for x in scored_items if x["arms"]["arm_on"]["score"] == 1 and x["arms"]["arm_off"]["score"] == 0]
    off_wins = [x["eval_item_id"] for x in scored_items if x["arms"]["arm_on"]["score"] == 0 and x["arms"]["arm_off"]["score"] == 1]
    both_right = [x["eval_item_id"] for x in scored_items if x["arms"]["arm_on"]["score"] == 1 and x["arms"]["arm_off"]["score"] == 1]
    both_wrong = [x["eval_item_id"] for x in scored_items if x["arms"]["arm_on"]["score"] == 0 and x["arms"]["arm_off"]["score"] == 0]
    prosp_gold_hits = [x["eval_item_id"] for x in scored_items if x["arm_on_prospective_hit_gold_session"]]

    out = {
        "judge_model": "google/gemini-3.5-flash-lite (arm-blinded, temp=0.0)",
        "judge_cost_usd": round(judge_cost_usd, 6),
        "aggregate": agg,
        "prospective_gold_session_hits": prosp_gold_hits,
        "paired_on_vs_off": {
            "on_only_correct": on_wins,
            "off_only_correct": off_wins,
            "both_correct": both_right,
            "both_incorrect": both_wrong,
        },
        "items": scored_items,
    }
    (PILOT_DIR / "pilot_12_scored_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "judge_cost_usd": out["judge_cost_usd"],
        "prospective_gold_session_hits": prosp_gold_hits,
        "aggregate": agg,
        "paired_on_vs_off": out["paired_on_vs_off"],
    }, indent=2))


if __name__ == "__main__":
    main()
