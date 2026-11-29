#!/usr/bin/env python3
"""
Second-Vendor Cross-Model Replication — Morphological Memory v2.1 (anthropic/claude-haiku-5.5, n=30, 90 trials).
Evaluates a deterministic 30-item stratified subset (5 per question_type, including all 4 _abs items)
of the heldout_60 slice on an independent vendor/architecture (Anthropic Claude Haiku 5.5 via OpenRouter),
consuming ZERO additional untouched reserve items (303 reserve items remain strictly locked).
"""
import copy
import gc
import hashlib
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
sys.path.insert(0, str(EVAL_ROOT))
import run_confirmatory_v21_heldout60 as r60

OUT_DIR = EVAL_ROOT / "replication_haiku55"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ID = "anthropic/claude-haiku-5.5"
HARD_CAP_USD = 3.00
REP_SEED = 20261128


def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(OUT_DIR / "rep_haiku55.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def select_30_subset() -> list[dict]:
    manifest_path = OUT_DIR / "rep30_manifest.json"
    scrubbed = json.loads((r60.OUT_DIR / "heldout_60_scrubbed_inputs.json").read_text(encoding="utf-8"))
    sealed = json.loads((r60.OUT_DIR / "heldout_60_sealed_key.json").read_text(encoding="utf-8"))
    scrub_by_id = {x["eval_item_id"]: x for x in scrubbed}

    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [scrub_by_id[eid] for eid in m["selected_eval_ids"]]

    rng = random.Random(REP_SEED)
    by_type = defaultdict(lambda: {"reg": [], "abs": []})
    for s in sealed:
        b = "abs" if s["is_abstention"] else "reg"
        by_type[s["question_type"]][b].append(s["eval_item_id"])

    chosen = []
    for t in sorted(by_type.keys()):
        reg = sorted(by_type[t]["reg"])
        ab = sorted(by_type[t]["abs"])
        rng.shuffle(reg)
        rng.shuffle(ab)
        if ab:
            chosen.append(ab[0])
            chosen.extend(reg[:4])
        else:
            chosen.extend(reg[:5])
    assert len(chosen) == 30
    rng.shuffle(chosen)
    manifest_path.write_text(json.dumps({
        "model_id": MODEL_ID,
        "seed": REP_SEED,
        "selected_count": len(chosen),
        "selected_eval_ids": chosen,
        "source_slice": "heldout_v2_1/heldout_60_scrubbed_inputs.json",
    }, indent=2), encoding="utf-8")
    return [scrub_by_id[eid] for eid in chosen]


def main():
    dex_pre = r60.dex_authoritative_state_signature()
    api_key = r60.read_openrouter_key_from_prod()
    dex_base = json.loads((r60.DEX_PROD_DIR / "settings.json").read_text(encoding="utf-8"))

    # Override model inside r60.build_arm_settings cleanly
    orig_build = r60.build_arm_settings
    def haiku_settings(arm_name: str, base_s: dict) -> dict:
        s = orig_build(arm_name, base_s)
        s["core"]["openrouter"]["model"] = MODEL_ID
        s["core"]["openrouter"]["thinking-level"] = "none"
        return s
    r60.build_arm_settings = haiku_settings
    r60.HARD_CAP_USD = HARD_CAP_USD

    items = select_30_subset()
    traces_path = OUT_DIR / "rep30_raw_traces.jsonl"
    completed = set()
    cum_spend = [0.0]
    if traces_path.exists():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed.add((rec["eval_item_id"], rec["arm"]))
                cum_spend[0] += float((rec.get("usage") or {}).get("cost_usd", 0.0) or 0.0)
        log(f"Resuming Haiku 5.5 replication: {len(completed)}/90 recorded, spend=${cum_spend[0]:.4f}")

    t0 = time.monotonic()
    for idx, item in enumerate(items, start=1):
        eid = item["eval_item_id"]
        arm_rng = random.Random(f"haiku55_{REP_SEED}_{eid}")
        arms = ["arm_b0", "arm_b1", "arm_a"]
        arm_rng.shuffle(arms)
        pending = [a for a in arms if (eid, a) not in completed]
        if not pending:
            continue

        base_dir = Path(f"/tmp/oa_rep_haiku_base_{eid}")
        try:
            base_mp, base_meta = r60.build_base_palace(base_dir, f"h55_{eid}", item["sessions"], api_key, dex_base)
            log(f"Base [{idx:2d}/30] {eid}: {base_meta['ingested_drawers']} drawers in {base_meta['base_ingest_elapsed_s']}s")
            for arm in pending:
                # Use distinct arm_dir prefix to avoid any collision with Task 3
                orig_eid = item["eval_item_id"]
                item_copy = dict(item)
                item_copy["eval_item_id"] = f"h55_{orig_eid}"
                try:
                    rec = r60.run_single_trial(item_copy, arm, base_mp, base_meta, api_key, dex_base, cum_spend)
                    rec["eval_item_id"] = orig_eid
                    rec["model_id"] = MODEL_ID
                except Exception as e:
                    rec = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "eval_item_id": orig_eid, "arm": arm, "model_id": MODEL_ID,
                        "status": "operational_error", "error": f"{type(e).__name__}: {e}",
                        "usage": {"cost_usd": 0.0}, "final_answer": "",
                    }
                with open(traces_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                completed.add((orig_eid, arm))
                u = rec.get("usage") or {}
                log(
                    f"Done {orig_eid} | {arm} -> {rec['status']} rounds={rec.get('rounds')} "
                    f"tools={rec.get('tool_call_count')} prime={rec.get('priming_fired')} "
                    f"cost=${u.get('cost_usd', 0.0):.5f} cum=${cum_spend[0]:.4f} wall={rec.get('query_wall_s')}s"
                )
        finally:
            shutil.rmtree(base_dir, ignore_errors=True)

    dex_post = r60.dex_authoritative_state_signature()
    summary = {
        "model_id": MODEL_ID,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "total_trials": len(completed),
        "cumulative_spend_usd": round(cum_spend[0], 6),
        "wall_clock_s": round(time.monotonic() - t0, 2),
        "dex_authoritative_state_unchanged": (dex_pre == dex_post),
    }
    (OUT_DIR / "rep30_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("HAIKU55 REP30 COMPLETE: " + json.dumps(summary))


if __name__ == "__main__":
    main()
