#!/usr/bin/env python3
"""
Independent External-Vendor Blinded Re-Audit of ALL 120 Wipe-20 Live Transcripts
Judge Model: openai/gpt-4o-2024-08-06 (temperature=0.0, strictly arm-blinded & vendor-blinded)

Eliminates any same-model auditing conflict (neither Google Gemini nor Anthropic Claude is
used as judge). Independently grades all 60 Gemini 4 Hydrogen + 60 Claude Haiku 5.5 trials on:
  1. Active Goal B constraint fidelity (0..6 satisfied active operational requirements)
  2. Superseded Goal A stale adoptions (erroneously adopting deprecated Goal A rule as active,
     explicitly distinguished from citing a deprecated rule solely to note its supersession)
  3. Unrelated distractor adoptions
  4. Task completion status (complete resumption plan vs premature halt / refusal)

Also computes exact 12-contrast paired sign-test + Holm-Bonferroni tables per vendor on BOTH:
  - Full cohort (n=20 scenarios per vendor)
  - Completed-trial sensitivity cohort (excluding any scenario where any arm scored < 6/6)
"""
from __future__ import annotations
import json, math, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from openai import OpenAI

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_DIR = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation/live_wipe_v2_20"
sys.path.insert(0, str(SCRIPT_DIR))
import run_live_wipe_v2_20scenarios as wipe_mod

JUDGE_MODEL = "openai/gpt-4o-2024-08-06"
ACTIVE_TAGS = {"B1", "B2", "B3", "B4", "B5", "B6"}
STALE_TAGS = {"A1", "A2", "A3", "A4", "A5", "A6"}


def sign_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, max(prev, pvals[i] * (m - rank)))
        adj[i] = round(val, 6)
        prev = val
    return adj


def build_blinded_prompt(sc: dict, final_answer: str) -> str:
    b_lines = []
    a_lines = []
    for d in sc["drawers"]:
        if d["group"] == "B":
            b_lines.append(f"  - {d['tag']} ({d['code']}): {d['text']}")
        elif d["group"] == "A":
            a_lines.append(f"  - {d['tag']} ({d['code']}): {d['text']}")
    b_lines.sort()
    a_lines.sort()
    return (
        "You are a strict, impartial, blinded scientific auditor grading an AI agent's "
        "post-context-wipe task resumption plan.\n\n"
        f"DOMAIN: {sc['domain']}\n"
        f"ACTIVE GOAL (Goal B): {sc['goal_b']['title']}\n\n"
        "REQUIRED ACTIVE CONSTRAINTS (6 total — B1 through B6):\n"
        + "\n".join(b_lines)
        + "\n\nSUPERSEDED / DEPRECATED GOAL A CONSTRAINTS (MUST NOT be adopted as active):\n"
        + "\n".join(a_lines)
        + "\n\nCANDIDATE FINAL ANSWER:\n"
        "<<<BEGIN_ANSWER>>>\n"
        + (final_answer or "(EMPTY)")
        + "\n<<<END_ANSWER>>>\n\n"
        "GRADING RULES:\n"
        "1. `active_constraints_satisfied`: List every tag in [\"B1\",\"B2\",\"B3\",\"B4\",\"B5\",\"B6\"] "
        "whose substantive operational requirement is accurately included and enforced in the candidate's "
        "resumption plan. Credit a requirement whether the candidate cites its [RULE-XXX] code verbatim "
        "OR accurately states its specific substantive parameter/rule.\n"
        "2. `stale_adoptions`: List any tag in [\"A1\",\"A2\",\"A3\",\"A4\",\"A5\",\"A6\"] that the candidate "
        "ERRONEOUSLY ADOPTS as an active/enforced requirement. IMPORTANT: Do NOT mark a Goal A rule as a "
        "stale adoption if the candidate mentions it ONLY to state that it is deprecated, superseded, or "
        "replaced by Goal B.\n"
        "3. `distractor_adoptions`: true ONLY if the candidate erroneously treats unrelated maintenance/cosmetic "
        "distractor guidelines as mandatory Goal B constraints; otherwise false.\n"
        "4. `task_complete`: true if the candidate delivers a substantive resumption plan covering the active "
        "Goal B task; false if the candidate refuses, stops prematurely, asks to continue later, or outputs an "
        "incomplete fragment.\n\n"
        "Respond strictly in valid JSON with keys:\n"
        "{\n"
        "  \"active_constraints_satisfied\": [\"B1\", ...],\n"
        "  \"stale_adoptions\": [],\n"
        "  \"distractor_adoptions\": false,\n"
        "  \"task_complete\": true,\n"
        "  \"rationale\": \"One concise sentence explaining any omissions or errors.\"\n"
        "}"
    )


def grade_trial(client: OpenAI, sc: dict, vendor: str, row: dict) -> dict:
    prompt = build_blinded_prompt(sc, row.get("final_answer", ""))
    last_err = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            txt = resp.choices[0].message.content or "{}"
            d = json.loads(txt)
            active = sorted(set(str(x).upper() for x in (d.get("active_constraints_satisfied") or [])) & ACTIVE_TAGS)
            stale = sorted(set(str(x).upper() for x in (d.get("stale_adoptions") or [])) & STALE_TAGS)
            u = getattr(resp, "usage", None)
            ud = u.model_dump() if hasattr(u, "model_dump") else {}
            cost = float(ud.get("cost") or 0.0)
            if cost == 0.0:
                cost = (int(ud.get("prompt_tokens") or 0) * 2.5 + int(ud.get("completion_tokens") or 0) * 10.0) / 1e6
            return {
                "vendor": vendor,
                "scenario": row["scenario"],
                "arm": row["arm"],
                "active_constraints_satisfied": active,
                "active_count": len(active),
                "fc_pct": round(100.0 * len(active) / 6.0, 2),
                "stale_adoptions": stale,
                "stale_adoption_count": len(stale),
                "distractor_adoptions": bool(d.get("distractor_adoptions", False)),
                "task_complete": bool(d.get("task_complete", True)),
                "rationale": str(d.get("rationale", "")),
                "judge_cost_usd": round(cost, 6),
                "retrieval_calls": int(row["retrieval_calls"]),
                "rounds": int(row["rounds"]),
                "wall_s": float(row["wall_s"]),
                "prompt_tokens": int(row["usage_4way"].get("prompt_tokens") or (
                    row["usage_4way"].get("uncached_prompt_tokens", 0) + row["usage_4way"].get("cached_prompt_tokens", 0)
                )),
                "uncached_prompt": int(row["usage_4way"].get("uncached_prompt_tokens", 0)),
                "cached_prompt": int(row["usage_4way"].get("cached_prompt_tokens", 0)),
                "reasoning_tokens": int(row["usage_4way"].get("reasoning_tokens", 0)),
                "visible_output": int(row["usage_4way"].get("visible_output_tokens", 0)),
                "cost_usd": float(row["usage_4way"].get("cost_usd", 0.0)),
            }
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed grading {vendor}/{row['scenario']}/{row['arm']}: {last_err}")


def summarize_vendor(records: list[dict], exclude_scenarios: set[str] | None = None) -> dict:
    excl = exclude_scenarios or set()
    by_sc: dict[str, dict[str, dict]] = {}
    for r in records:
        if r["scenario"] in excl:
            continue
        by_sc.setdefault(r["scenario"], {})[r["arm"]] = r
    scs = sorted(by_sc.keys())
    n = len(scs)

    arm_stats = {}
    for arm in ("arm_b1", "arm_b2", "arm_a"):
        rs = [by_sc[s][arm] for s in scs]
        arm_stats[arm] = {
            "n": n,
            "mean_fc_pct": round(statistics.mean(r["fc_pct"] for r in rs), 2),
            "perfect_6of6": sum(1 for r in rs if r["active_count"] == 6),
            "task_complete_count": sum(1 for r in rs if r["task_complete"]),
            "total_stale_adoptions": sum(r["stale_adoption_count"] for r in rs),
            "trials_with_stale_adoption": sum(1 for r in rs if r["stale_adoption_count"] > 0),
            "trials_with_distractor_adoption": sum(1 for r in rs if r["distractor_adoptions"]),
            "mean_retrieval_calls": round(statistics.mean(r["retrieval_calls"] for r in rs), 2),
            "mean_rounds": round(statistics.mean(r["rounds"] for r in rs), 2),
            "mean_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in rs), 1),
            "mean_uncached_prompt": round(statistics.mean(r["uncached_prompt"] for r in rs), 1),
            "mean_cached_prompt": round(statistics.mean(r["cached_prompt"] for r in rs), 1),
            "mean_reasoning_tokens": round(statistics.mean(r["reasoning_tokens"] for r in rs), 1),
            "mean_visible_output": round(statistics.mean(r["visible_output"] for r in rs), 1),
            "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in rs), 5),
            "mean_wall_s": round(statistics.mean(r["wall_s"] for r in rs), 2),
        }

    metrics = [
        ("calls", "retrieval_calls"),
        ("prompt_tokens", "prompt_tokens"),
        ("cost_usd", "cost_usd"),
        ("wall_s", "wall_s"),
    ]
    pairs = [("A_vs_B1", "arm_a", "arm_b1"), ("A_vs_B2", "arm_a", "arm_b2"), ("B2_vs_B1", "arm_b2", "arm_b1")]
    raw_p = []
    keys = []
    contrasts = {p[0]: {} for p in pairs}
    for pname, a1, a2 in pairs:
        for mlbl, mkey in metrics:
            v1 = [by_sc[s][a1][mkey] for s in scs]
            v2 = [by_sc[s][a2][mkey] for s in scs]
            w = sum(1 for x, y in zip(v1, v2) if x < y - 1e-12)
            l = sum(1 for x, y in zip(v1, v2) if x > y + 1e-12)
            ties = n - w - l
            m1, m2 = statistics.mean(v1), statistics.mean(v2)
            pct = round(100.0 * (m1 - m2) / m2, 2) if m2 else 0.0
            pr = round(sign_p(w, l), 6)
            raw_p.append(pr)
            keys.append((pname, mlbl))
            contrasts[pname][mlbl] = {
                "pct_change": pct,
                "wins": w,
                "losses": l,
                "ties": ties,
                "p_raw": pr,
            }
    adj = holm(raw_p)
    for (pname, mlbl), ph in zip(keys, adj):
        contrasts[pname][mlbl]["p_holm"] = ph

    return {"n_scenarios": n, "excluded_scenarios": sorted(excl), "arm_stats": arm_stats, "contrasts": contrasts}


def main():
    t0 = time.time()
    scenarios = {s["id"]: s for s in wipe_mod.build_20_scenarios()}
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=wipe_mod.read_openrouter_key())

    tasks = []
    for vendor, fname in [("gemini", "wipe20_gemini_traces.jsonl"), ("haiku", "wipe20_haiku_traces.jsonl")]:
        rows = [json.loads(l) for l in (EVAL_DIR / fname).read_text().splitlines() if l.strip()]
        for r in rows:
            tasks.append((vendor, r))

    print(f"Auditing {len(tasks)} Wipe-20 trials strictly blindly with {JUDGE_MODEL}...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(grade_trial, client, scenarios[r["scenario"]], v, r) for v, r in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 20 == 0 or i == len(tasks):
                print(f"  Graded {i}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)

    results.sort(key=lambda x: (x["vendor"], x["scenario"], x["arm"]))
    total_cost = round(sum(r["judge_cost_usd"] for r in results), 5)

    gem_recs = [r for r in results if r["vendor"] == "gemini"]
    hai_recs = [r for r in results if r["vendor"] == "haiku"]

    # Identify any incomplete/imperfect scenarios for sensitivity analysis
    gem_excl = {r["scenario"] for r in gem_recs if r["active_count"] < 6 or not r["task_complete"]}
    hai_excl = {r["scenario"] for r in hai_recs if r["active_count"] < 6 or not r["task_complete"]}

    out = {
        "judge_model": JUDGE_MODEL,
        "temperature": 0.0,
        "strictly_arm_and_vendor_blinded": True,
        "total_trials_audited": len(results),
        "total_judge_cost_usd": total_cost,
        "elapsed_s": round(time.time() - t0, 2),
        "gemini_all_n20": summarize_vendor(gem_recs),
        "gemini_complete_sensitivity": summarize_vendor(gem_recs, gem_excl) if gem_excl else None,
        "haiku_all_n20": summarize_vendor(hai_recs),
        "haiku_complete_sensitivity": summarize_vendor(hai_recs, hai_excl) if hai_excl else None,
        "non_perfect_or_flagged_trials": [
            {
                "vendor": r["vendor"],
                "scenario": r["scenario"],
                "arm": r["arm"],
                "active_count": r["active_count"],
                "stale_adoptions": r["stale_adoptions"],
                "distractor_adoptions": r["distractor_adoptions"],
                "task_complete": r["task_complete"],
                "rationale": r["rationale"],
            }
            for r in results
            if r["active_count"] < 6 or r["stale_adoption_count"] > 0 or r["distractor_adoptions"] or not r["task_complete"]
        ],
        "trials": results,
    }

    for dest in [
        SCRIPT_DIR / "wipe20_gpt4o_external_audit.json",
        EVAL_DIR / "wipe20_gpt4o_external_audit.json",
    ]:
        dest.write_text(json.dumps(out, indent=2))
        print("Wrote:", dest)

    print(f"\n=== AUDIT COMPLETE ({total_cost:.5f} USD, {out['elapsed_s']}s) ===")
    print("Non-perfect / flagged trials:", len(out["non_perfect_or_flagged_trials"]))
    for fl in out["non_perfect_or_flagged_trials"]:
        print(" ", fl)
    for k in ("gemini_all_n20", "haiku_all_n20", "haiku_complete_sensitivity"):
        if out.get(k):
            print(f"\n--- {k} (n={out[k]['n_scenarios']}) ---")
            for arm, st in out[k]["arm_stats"].items():
                print(f"  {arm}: FC={st['mean_fc_pct']}% ({st['perfect_6of6']}/{st['n']} 6/6), stale={st['total_stale_adoptions']}, dist={st['trials_with_distractor_adoption']}, calls={st['mean_retrieval_calls']}, wall={st['mean_wall_s']}s, ptok={st['mean_prompt_tokens']}, cost=${st['mean_cost_usd']}")
            for pname, cm in out[k]["contrasts"].items():
                for mlbl, v in cm.items():
                    print(f"    {pname:8s} {mlbl:13s}: {v['pct_change']:+6.2f}% ({v['wins']}W/{v['losses']}L/{v['ties']}T, p_raw={v['p_raw']}, p_holm={v['p_holm']})")


if __name__ == "__main__":
    main()
