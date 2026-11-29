#!/usr/bin/env python3
"""
Sub-task 4C: Zero-Pseudoreplication Wave 2 Confirmatory Expansion (Morphological Memory v2.1)
Draws 90 fresh untouched LongMemEval items strictly from the 303 locked reserve items:
  - 60 fresh items for google/gemini-4-hydrogen (w_01..w_60; 10/category, 4 _abs) -> total 156 independent Gemini items (120 v2.1)
  - 30 STRICTLY DISJOINT items for anthropic/claude-haiku-5.5 (hd_01..hd_30; 5/category, 4 _abs; ZERO overlap with ANY Gemini item!)
  -> Total strictly independent non-overlapping sealed items = 36 + 60 + 60 + 30 = 186 (zero double-counting; 213 reserve items remain locked).
Both vendors run at explicitly matched reasoning.effort='low' on frozen code_snapshot_v2_1/src.
Scored exclusively with the official LongMemEval judge `openai/gpt-4o-2024-08-06` (temp=0.0, zero manual overrides).
"""
import argparse, gc, hashlib, json, os, random, shutil, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from openai import OpenAI

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
OUT_DIR = EVAL_ROOT / "heldout_v2_1_wave2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EVAL_ROOT))
sys.path.insert(0, str(EVAL_ROOT / "heldout_v2_1"))
import run_confirmatory_v21_heldout60 as r60
import score_confirmatory_v21_heldout60 as s60
import rescore_gpt4o_official as r4o

WAVE2_SEED = 20261129
HARD_CAP_USD = 5.50


def prepare_disjoint_splits():
    g_scrub_p = OUT_DIR / "wave2_gemini60_scrubbed_inputs.json"
    g_seal_p = OUT_DIR / "wave2_gemini60_sealed_key.json"
    h_scrub_p = OUT_DIR / "wave2_haiku30_disjoint_scrubbed_inputs.json"
    h_seal_p = OUT_DIR / "wave2_haiku30_disjoint_sealed_key.json"
    manifest_p = OUT_DIR / "wave2_disjoint_manifest.json"

    if all(p.exists() for p in (g_scrub_p, g_seal_p, h_scrub_p, h_seal_p, manifest_p)):
        return json.loads(g_scrub_p.read_text()), json.loads(h_scrub_p.read_text()), json.loads(manifest_p.read_text())

    split_m = json.loads((EVAL_ROOT / "pilot_v039/dataset_split_manifest.json").read_text())
    h36_m = json.loads((EVAL_ROOT / "heldout_v2/heldout_36_manifest.json").read_text())
    h60_m = json.loads((EVAL_ROOT / "heldout_v2_1/heldout_60_manifest.json").read_text())

    dev_ids = set(split_m["dev_pool_ids"])
    all_ho = set(split_m["heldout_pool_ids"])
    used_ids = set(h36_m["selected_question_ids"]) | set(h60_m["selected_question_ids"])
    reserve_303 = all_ho - used_ids
    assert len(reserve_303) == 303, f"Expected 303 reserve, got {len(reserve_303)}"
    assert not (dev_ids & reserve_303)

    data = json.loads((EVAL_ROOT / "datasets/longmemeval_s_cleaned.json").read_text())
    by_qid = {str(x["question_id"]): x for x in data}

    rng = random.Random(WAVE2_SEED)
    by_type = defaultdict(lambda: {"regular": [], "abs": []})
    for qid in sorted(reserve_303):
        item = by_qid[qid]
        b = "abs" if qid.endswith("_abs") else "regular"
        by_type[str(item["question_type"])][b].append(item)

    target_types = [
        "single-session-user", "single-session-assistant", "single-session-preference",
        "temporal-reasoning", "knowledge-update", "multi-session",
    ]

    g_quotas = {
        "knowledge-update": 11, "multi-session": 11, "temporal-reasoning": 11,
        "single-session-user": 11, "single-session-assistant": 11, "single-session-preference": 5,
    }
    h_quotas = {
        "knowledge-update": 6, "multi-session": 6, "temporal-reasoning": 6,
        "single-session-user": 5, "single-session-assistant": 5, "single-session-preference": 2,
    }
    gemini_raw, haiku_raw = [], []
    for t in target_types:
        reg = sorted(by_type[t]["regular"], key=lambda x: str(x["question_id"]))
        ab = sorted(by_type[t]["abs"], key=lambda x: str(x["question_id"]))
        rng.shuffle(reg)
        rng.shuffle(ab)
        gq, hq = g_quotas[t], h_quotas[t]
        g_ab = 1 if len(ab) >= 1 else 0
        h_ab = 1 if len(ab) >= 2 else 0
        gemini_raw.extend(ab[:g_ab] + reg[: gq - g_ab])
        haiku_raw.extend(ab[g_ab : g_ab + h_ab] + reg[gq - g_ab : (gq - g_ab) + (hq - h_ab)])

    assert len(gemini_raw) == 60 and len(haiku_raw) == 30
    rng.shuffle(gemini_raw)
    rng.shuffle(haiku_raw)

    g_qids = [str(x["question_id"]) for x in gemini_raw]
    h_qids = [str(x["question_id"]) for x in haiku_raw]
    assert len(set(g_qids) & set(h_qids)) == 0, "OVERLAP between Gemini Wave 2 and Haiku Disjoint!"
    assert len((set(g_qids) | set(h_qids)) & used_ids) == 0, "OVERLAP with prior heldout slices!"
    assert len((set(g_qids) | set(h_qids)) & dev_ids) == 0, "OVERLAP with dev_pool_ids!"

    def pack(raw_list, prefix):
        scrubbed, sealed = [], []
        for idx, raw in enumerate(raw_list, start=1):
            raw_qid = str(raw["question_id"])
            eid = f"{prefix}_{idx:02d}"
            ans_set = set(raw.get("answer_session_ids") or [])
            raw_sids = raw.get("haystack_session_ids") or []
            raw_dates = raw.get("haystack_dates") or []
            raw_sess = raw.get("haystack_sessions") or []
            ans_idx = [i for i, sid in enumerate(raw_sids) if sid in ans_set or str(sid).startswith("answer_")]
            clean_s, excerpts = [], []
            for s_idx, turns in enumerate(raw_sess):
                s_date = str(raw_dates[s_idx]) if s_idx < len(raw_dates) else "Unknown Date"
                ct = [{"role": str(t.get("role", "user")), "content": str(t.get("content", ""))} for t in turns]
                clean_s.append({"session_num": s_idx + 1, "date": s_date, "turns": ct})
                if s_idx in ans_idx:
                    excerpts.append({"session_num": s_idx + 1, "date": s_date, "text": "\n".join(f"{t['role']}: {t['content']}" for t in ct)[:6000]})
            scrubbed.append({"eval_item_id": eid, "question_date": str(raw["question_date"]), "question": str(raw["question"]), "sessions": clean_s})
            sealed.append({
                "eval_item_id": eid, "raw_question_id": raw_qid, "question_type": str(raw["question_type"]),
                "is_abstention": raw_qid.endswith("_abs"), "question_date": str(raw["question_date"]),
                "question": str(raw["question"]), "answer": raw["answer"],
                "gold_session_nums": [i + 1 for i in ans_idx], "gold_session_excerpts": excerpts,
            })
        return scrubbed, sealed

    g_scrub, g_seal = pack(gemini_raw, "w")
    h_scrub, h_seal = pack(haiku_raw, "hd")

    g_scrub_p.write_text(json.dumps(g_scrub, indent=2), encoding="utf-8")
    g_seal_p.write_text(json.dumps(g_seal, indent=2), encoding="utf-8")
    os.chmod(g_seal_p, 0o400)
    h_scrub_p.write_text(json.dumps(h_scrub, indent=2), encoding="utf-8")
    h_seal_p.write_text(json.dumps(h_seal, indent=2), encoding="utf-8")
    os.chmod(h_seal_p, 0o400)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": WAVE2_SEED,
        "gemini_wave2_count": len(g_qids),
        "haiku_disjoint_count": len(h_qids),
        "gemini_wave2_question_ids": g_qids,
        "haiku_disjoint_question_ids": h_qids,
        "overlap_with_dev": 0,
        "overlap_with_heldout36": 0,
        "overlap_with_heldout60": 0,
        "overlap_between_gemini_wave2_and_haiku_disjoint": 0,
        "remaining_untouched_reserve_count": len(reserve_303) - len(g_qids) - len(h_qids),
        "snapshot_hashes": r60.snapshot_core_hashes(),
    }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return g_scrub, h_scrub, manifest


def run_vendor_slice(tag: str, model_id: str, items: list[dict], traces_path: Path, api_key: str, dex_base: dict, cum_spend: list):
    orig_build = r60.build_arm_settings
    def custom_settings(arm_name: str, base_s: dict) -> dict:
        s = orig_build(arm_name, base_s)
        s["core"]["openrouter"]["model"] = model_id
        s["core"]["openrouter"]["thinking-level"] = "low"  # strictly matched effort='low'
        return s
    r60.build_arm_settings = custom_settings
    r60.HARD_CAP_USD = HARD_CAP_USD

    done = set()
    if traces_path.exists():
        for ln in traces_path.read_text().splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("status") == "ok":
                    done.add((rec["eval_item_id"], rec["arm"]))
                cum_spend[0] += float((rec.get("usage") or {}).get("cost_usd", 0.0) or 0.0)
        print(f"[{tag}] Resuming: {len(done)}/{len(items)*3} ok, cum=${cum_spend[0]:.4f}", flush=True)

    for idx, item in enumerate(items, start=1):
        eid = item["eval_item_id"]
        arm_rng = random.Random(f"w2_{tag}_{WAVE2_SEED}_{eid}")
        arms = ["arm_b0", "arm_b1", "arm_a"]
        arm_rng.shuffle(arms)
        pending = [a for a in arms if (eid, a) not in done]
        if not pending:
            continue

        base_dir = Path(f"/tmp/oa_w2_{tag}_base_{eid}")
        try:
            base_mp, base_meta = r60.build_base_palace(base_dir, f"w2_{tag}_{eid}", item["sessions"], api_key, dex_base)
            for arm in pending:
                item_copy = dict(item)
                item_copy["eval_item_id"] = f"w2_{tag}_{eid}"
                print(f"[{tag} {idx}/{len(items)}] {eid} | {arm} (cum=${cum_spend[0]:.4f})...", flush=True)
                try:
                    rec = r60.run_single_trial(item_copy, arm, base_mp, base_meta, api_key, dex_base, cum_spend)
                    rec["eval_item_id"] = eid
                    rec["model_id"] = model_id
                except Exception as e:
                    rec = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "eval_item_id": eid, "arm": arm, "model_id": model_id,
                        "status": "operational_error", "error": f"{type(e).__name__}: {e}",
                        "usage": {"cost_usd": 0.0}, "final_answer": "",
                    }
                with open(traces_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                if rec.get("status") == "ok":
                    done.add((eid, arm))
                u = rec.get("usage") or {}
                print(
                    f"  -> {rec.get('status')} tools={rec.get('tool_call_count')} ptok={u.get('prompt_tokens')}(cache={u.get('cached_tokens')}) "
                    f"rtok={u.get('reasoning_tokens')} cost=${u.get('cost_usd', 0):.5f} {rec.get('query_wall_s')}s",
                    flush=True,
                )
        finally:
            r60.evict_chroma_clients()
            shutil.rmtree(base_dir, ignore_errors=True)


def score_with_gpt4o(name: str, traces_path: Path, sealed_path: Path, out_path: Path):
    sealed = {x["eval_item_id"]: x for x in json.loads(sealed_path.read_text())}
    traces = {}
    for ln in traces_path.read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("status") == "ok":
                traces[(r["eval_item_id"], r["arm"])] = r
    jobs = sorted(traces.keys())
    print(f"[{name}] Grading {len(jobs)} trials with openai/gpt-4o-2024-08-06...", flush=True)

    def _work(key):
        eid, arm = key
        sc, reason, cost = r4o.grade_one(sealed[eid], traces[key]["final_answer"])
        return eid, arm, sc, reason, cost

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_work, jobs))

    scores_by_item, reasons_by_item, total_cost = {}, {}, 0.0
    for eid, arm, sc, reason, cost in results:
        scores_by_item.setdefault(eid, {})[arm] = sc
        reasons_by_item.setdefault(eid, {})[arm] = reason
        total_cost += cost

    n_items = len(scores_by_item)
    arm_totals = {a: sum(scores_by_item[eid][a] for eid in scores_by_item) for a in ("arm_b0", "arm_b1", "arm_a")}
    def contrast(a1, a2):
        w1 = sum(1 for eid in scores_by_item if scores_by_item[eid][a1] == 1 and scores_by_item[eid][a2] == 0)
        w2 = sum(1 for eid in scores_by_item if scores_by_item[eid][a1] == 0 and scores_by_item[eid][a2] == 1)
        return {"wins": w1, "losses": w2, "mcnemar_p": round(s60.exact_mcnemar_p(w2, w1), 6)}

    out = {
        "slice": name,
        "judge_model": "openai/gpt-4o-2024-08-06",
        "n_items": n_items,
        "judge_cost_usd": round(total_cost, 6),
        "arm_accuracy": {a: {"correct": arm_totals[a], "pct": round(100.0 * arm_totals[a] / n_items, 2), "wilson_ci95": list(s60.wilson_ci(arm_totals[a], n_items))} for a in ("arm_b0", "arm_b1", "arm_a")},
        "paired_contrasts": {"B1_vs_B0": contrast("arm_b1", "arm_b0"), "A_vs_B0": contrast("arm_a", "arm_b0"), "A_vs_B1": contrast("arm_a", "arm_b1")},
        "items": [
            {"eval_item_id": eid, "question_type": sealed[eid]["question_type"], "is_abstention": sealed[eid]["is_abstention"], "scores": scores_by_item[eid], "reasons": reasons_by_item[eid]}
            for eid in sorted(scores_by_item)
        ],
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[{name}] SCORED cost=${total_cost:.4f} | acc={arm_totals}/{n_items} | contrasts={out['paired_contrasts']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--only", choices=["all", "gemini", "haiku"], default="all")
    args = parser.parse_args()

    g_scrub, h_scrub, manifest = prepare_disjoint_splits()
    print("Prepared strictly disjoint Wave 2 splits:", json.dumps({k: v for k, v in manifest.items() if not k.endswith("_ids") and k != "snapshot_hashes"}, indent=2), flush=True)
    if args.prepare_only:
        return

    dex_pre = r60.dex_authoritative_state_signature()
    api_key = r60.read_openrouter_key_from_prod()
    dex_base = json.loads((r60.DEX_PROD_DIR / "settings.json").read_text())
    cum_spend = [0.0]

    if args.only in ("all", "haiku"):
        ht = OUT_DIR / "wave2_haiku30_disjoint_raw_traces.jsonl"
        run_vendor_slice("haiku30_disjoint", "anthropic/claude-haiku-5.5", h_scrub, ht, api_key, dex_base, cum_spend)
        score_with_gpt4o("wave2_haiku30_disjoint", ht, OUT_DIR / "wave2_haiku30_disjoint_sealed_key.json", OUT_DIR / "wave2_haiku30_disjoint_scored_gpt4o.json")

    if args.only in ("all", "gemini"):
        gt = OUT_DIR / "wave2_gemini60_raw_traces.jsonl"
        run_vendor_slice("gemini60_wave2", "google/gemini-4-hydrogen", g_scrub, gt, api_key, dex_base, cum_spend)
        score_with_gpt4o("wave2_gemini60", gt, OUT_DIR / "wave2_gemini60_sealed_key.json", OUT_DIR / "wave2_gemini60_scored_gpt4o.json")

    dex_post = r60.dex_authoritative_state_signature()
    print(f"\n=== WAVE 2 COMPLETE | dex_unchanged={dex_pre == dex_post} | total_trial_spend=${cum_spend[0]:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
