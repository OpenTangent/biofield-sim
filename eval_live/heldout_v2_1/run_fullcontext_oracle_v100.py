#!/usr/bin/env python3
"""
Sub-task 4A: Full-Context (n=30 stratified rep30 subset) & Oracle (n=60 full heldout_60 slice)
ceilings on google/gemini-4-hydrogen (reasoning.effort='low'), scored arm-blinded with the
official LongMemEval judge openai/gpt-4o-2024-08-06 (temp=0.0).
Logs full 4-way OpenRouter token usage (uncached_prompt, cached_prompt, reasoning, visible_output)
and real provider-billed USD.
"""
import json, math, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
sys.path.insert(0, str(EVAL_ROOT))
import score_confirmatory_v21_heldout60 as s60

MODEL_ID = "google/gemini-4-hydrogen"
JUDGE_MODEL = "openai/gpt-4o-2024-08-06"
HARD_CAP_USD = 8.00

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=s60.read_key())


def format_session(sess: dict) -> str:
    lines = [f"[Session {sess['session_num']:03d} | Date: {sess['date']}]"]
    for t in sess["turns"]:
        role = "User" if t["role"] == "user" else "Assistant"
        lines.append(f"{role}: {t['content']}")
    return "\n".join(lines)


def call_gemini(prompt: str) -> tuple[str, dict, float]:
    t0 = time.monotonic()
    resp = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful, accurate assistant with access to a user's past conversation history. "
                    "Answer the user's question accurately based strictly on the provided sessions. "
                    "If the requested fact is not present in the history (or relies on a false premise), "
                    "explicitly state that it is not found in the conversation records rather than guessing."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        extra_body={"reasoning": {"effort": "low"}},
    )
    wall_s = round(time.monotonic() - t0, 3)
    ans = (resp.choices[0].message.content or "").strip()
    ud = resp.usage.model_dump() if getattr(resp, "usage", None) and hasattr(resp.usage, "model_dump") else {}
    ptoks = int(ud.get("prompt_tokens") or 0)
    ctoks = int(ud.get("completion_tokens") or 0)
    cached = int((ud.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    reason = int((ud.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    cost = float(ud.get("cost") or 0.0)
    usage = {
        "prompt_tokens": ptoks,
        "uncached_prompt_tokens": max(0, ptoks - cached),
        "cached_prompt_tokens": cached,
        "completion_tokens": ctoks,
        "reasoning_tokens": reason,
        "visible_output_tokens": max(0, ctoks - reason),
        "cost_usd": round(cost, 6),
    }
    return ans, usage, wall_s


def grade_gpt4o(gold: dict, pred: str) -> tuple[int, str, float]:
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": s60.build_judge_prompt(gold, pred)}],
    )
    d = json.loads(resp.choices[0].message.content or "{}")
    sc = 1 if int(d.get("score", 0)) == 1 else 0
    ud = resp.usage.model_dump() if getattr(resp, "usage", None) and hasattr(resp.usage, "model_dump") else {}
    cost = float(ud.get("cost") or 0.0)
    return sc, str(d.get("reason", "")), cost


def main():
    scrub = {x["eval_item_id"]: x for x in json.loads((EVAL_ROOT / "heldout_v2_1/heldout_60_scrubbed_inputs.json").read_text())}
    sealed = {x["eval_item_id"]: x for x in json.loads((EVAL_ROOT / "heldout_v2_1/heldout_60_sealed_key.json").read_text())}
    rep30_ids = set(json.loads((EVAL_ROOT / "replication_haiku55/rep30_manifest.json").read_text())["selected_eval_ids"])

    out_traces = EVAL_ROOT / "heldout_v2_1/fullcontext_oracle_traces.jsonl"
    done = {}
    cum_cost = 0.0
    if out_traces.exists():
        for ln in out_traces.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[(r["mode"], r["eval_item_id"])] = r
                cum_cost += float(r["usage_4way"]["cost_usd"]) + float(r.get("judge_cost_usd", 0.0))

    # 1. Oracle ceiling on all 60 heldout_60 items
    for eid in sorted(scrub.keys()):
        if ("oracle", eid) in done:
            continue
        if cum_cost >= HARD_CAP_USD:
            raise RuntimeError("HARD_CAP_USD exceeded")
        item = scrub[eid]
        gold = sealed[eid]
        gold_nums = set(gold.get("gold_session_nums") or [])
        if not gold_nums:
            # For _abs items without gold_session_nums, pass top excerpts if available or first 2 sessions
            ex = gold.get("gold_session_excerpts") or []
            gold_nums = {e["session_num"] for e in ex}
        sel_sessions = [s for s in item["sessions"] if s["session_num"] in gold_nums]
        ctx = "\n\n---\n\n".join(format_session(s) for s in sel_sessions) if sel_sessions else "(No matching session in history.)"
        prompt = f"Conversation History (Gold Sessions Only):\n\n{ctx}\n\n---\nCurrent Date: {item['question_date']}\nUser Question: {item['question']}"
        ans, usage, wall_s = call_gemini(prompt)
        sc, reason, jcost = grade_gpt4o(gold, ans)
        rec = {
            "mode": "oracle", "eval_item_id": eid, "in_rep30": (eid in rep30_ids),
            "question_type": gold["question_type"], "is_abstention": gold["is_abstention"],
            "score_gpt4o": sc, "judge_reason": reason, "judge_cost_usd": round(jcost, 6),
            "usage_4way": usage, "wall_s": wall_s, "final_answer": ans,
        }
        with open(out_traces, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        done[("oracle", eid)] = rec
        cum_cost += usage["cost_usd"] + jcost
        print(f"[oracle {eid}] sc={sc} ptok={usage['prompt_tokens']} cost=${usage['cost_usd']:.5f} {wall_s}s (cum=${cum_cost:.3f})", flush=True)

    # 2. Full-Context baseline on the stratified n=30 rep30 subset
    for eid in sorted(rep30_ids):
        if ("full_context", eid) in done:
            continue
        if cum_cost >= HARD_CAP_USD:
            raise RuntimeError("HARD_CAP_USD exceeded")
        item = scrub[eid]
        gold = sealed[eid]
        ctx = "\n\n---\n\n".join(format_session(s) for s in item["sessions"])
        prompt = f"Complete Conversation History:\n\n{ctx}\n\n---\nCurrent Date: {item['question_date']}\nUser Question: {item['question']}"
        ans, usage, wall_s = call_gemini(prompt)
        sc, reason, jcost = grade_gpt4o(gold, ans)
        rec = {
            "mode": "full_context", "eval_item_id": eid, "in_rep30": True,
            "question_type": gold["question_type"], "is_abstention": gold["is_abstention"],
            "score_gpt4o": sc, "judge_reason": reason, "judge_cost_usd": round(jcost, 6),
            "usage_4way": usage, "wall_s": wall_s, "final_answer": ans,
        }
        with open(out_traces, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        done[("full_context", eid)] = rec
        cum_cost += usage["cost_usd"] + jcost
        print(f"[full_context {eid}] sc={sc} ptok={usage['prompt_tokens']}(cache={usage['cached_prompt_tokens']}) rtok={usage['reasoning_tokens']} cost=${usage['cost_usd']:.4f} {wall_s}s (cum=${cum_cost:.3f})", flush=True)

    # Summarize
    def summarize(rows):
        n = len(rows)
        corr = sum(r["score_gpt4o"] for r in rows)
        return {
            "n": n,
            "correct": corr,
            "pct": round(100.0 * corr / n, 2),
            "wilson_ci95": list(s60.wilson_ci(corr, n)),
            "mean_prompt_tokens": round(sum(r["usage_4way"]["prompt_tokens"] for r in rows) / n, 1),
            "mean_cached_prompt": round(sum(r["usage_4way"]["cached_prompt_tokens"] for r in rows) / n, 1),
            "mean_reasoning_tokens": round(sum(r["usage_4way"]["reasoning_tokens"] for r in rows) / n, 1),
            "mean_visible_output": round(sum(r["usage_4way"]["visible_output_tokens"] for r in rows) / n, 1),
            "mean_cost_usd": round(sum(r["usage_4way"]["cost_usd"] for r in rows) / n, 5),
            "mean_wall_s": round(sum(r["wall_s"] for r in rows) / n, 2),
        }

    or60 = [done[("oracle", eid)] for eid in sorted(scrub) if ("oracle", eid) in done]
    or30 = [r for r in or60 if r["in_rep30"]]
    fc30 = [done[("full_context", eid)] for eid in sorted(rep30_ids) if ("full_context", eid) in done]
    summary = {
        "model_id": MODEL_ID,
        "judge_model": JUDGE_MODEL,
        "total_cost_usd": round(cum_cost, 5),
        "oracle_n60": summarize(or60),
        "oracle_n30_rep30": summarize(or30),
        "full_context_n30_rep30": summarize(fc30),
    }
    (EVAL_ROOT / "heldout_v2_1/fullcontext_oracle_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== FULL-CONTEXT & ORACLE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
