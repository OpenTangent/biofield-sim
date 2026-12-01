#!/usr/bin/env python3
"""
Sub-task 4B: Re-score heldout_36 (Gemini), heldout_60 (Gemini), and rep30 (Haiku) trials using
the official LongMemEval judge model `openai/gpt-4o-2024-08-06` (temp=0.0, strictly arm-blinded,
zero manual overrides) with the custom JSON grading rubric in `score_confirmatory_v21_heldout60.py`
(up to 3 x 4,500-char `gold_session_excerpts` on `_abs` items; note that `heldout_36_sealed_key.json`
stores 3,500-char excerpts per gold session, so `heldout_36` effectively passes 3,500 chars/excerpt).

Computes exact inter-judge agreement & Cohen's kappa against prior `google/gemini-3.5-flash-lite`
scores across all trials (including every concordant item).

Author: Andrew Craucamp (AI implementation & audit assistance: Amity / Open Amity)
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_EVAL_ROOT = Path(
    os.environ.get(
        "BIOFIELD_EVAL_ROOT",
        str(Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"),
    )
)
DEFAULT_AGENT_DIR = Path(
    os.environ.get(
        "OPENAMITY_AGENT_DIR",
        str(
            Path(
                os.environ.get(
                    "OPENAMITY_DATA_DIR",
                    str(Path.home() / ".var/app/com.openamity.OpenAmity/data"),
                )
            )
            / "agents/fff58493-a52b-4fa4-afbc-151164308b05"
        ),
    )
)

for _cand in (SCRIPT_DIR.parent, DEFAULT_EVAL_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import score_confirmatory_v21_heldout60 as s60

JUDGE_MODEL = "openai/gpt-4o-2024-08-06"
_CLIENT = None


def read_api_key(agent_dir: Path | None = None) -> str:
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip().strip('"').strip("'")
    if env_key:
        return env_key
    target_dir = agent_dir if agent_dir is not None else DEFAULT_AGENT_DIR
    env_file = target_dir / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("OPENROUTER_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return s60.read_key()


def get_client(agent_dir: Path | None = None):
    global _CLIENT
    if _CLIENT is None:
        from openai import OpenAI
        _CLIENT = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=read_api_key(agent_dir))
    return _CLIENT


def cohens_kappa(y1: list[int], y2: list[int]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    p1_1 = sum(y1) / n
    p2_1 = sum(y2) / n
    pe = p1_1 * p2_1 + (1 - p1_1) * (1 - p2_1)
    return 1.0 if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def grade_one(gold: dict, pred: str, client=None) -> tuple[int, str, float]:
    cli = client if client is not None else get_client()
    prompt = s60.build_judge_prompt(gold, pred)
    resp = cli.chat.completions.create(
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


def slice_registry(eval_root: Path) -> dict[str, tuple[str, Path, Path, Path, Path]]:
    return {
        "heldout_36": (
            "heldout_36_gemini",
            eval_root / "heldout_v2/heldout_36_raw_traces.jsonl",
            eval_root / "heldout_v2/heldout_36_sealed_key.json",
            eval_root / "heldout_v2/heldout_36_scored_results.json",
            eval_root / "heldout_v2/heldout_36_scored_gpt4o.json",
        ),
        "heldout_60": (
            "heldout_60_gemini",
            eval_root / "heldout_v2_1/heldout_60_raw_traces.jsonl",
            eval_root / "heldout_v2_1/heldout_60_sealed_key.json",
            eval_root / "heldout_v2_1/heldout_60_scored_results.json",
            eval_root / "heldout_v2_1/heldout_60_scored_gpt4o.json",
        ),
        "rep30": (
            "rep30_haiku55",
            eval_root / "replication_haiku55/rep30_raw_traces.jsonl",
            eval_root / "heldout_v2_1/heldout_60_sealed_key.json",
            eval_root / "replication_haiku55/rep30_scored_results.json",
            eval_root / "replication_haiku55/rep30_scored_gpt4o.json",
        ),
    }


def run_slice(
    name: str,
    traces_path: Path,
    sealed_path: Path,
    prior_scored_path: Path,
    out_path: Path,
    client=None,
    dry_run: bool = False,
):
    sealed = {x["eval_item_id"]: x for x in json.loads(sealed_path.read_text(encoding="utf-8"))}
    prior = {x["eval_item_id"]: x["scores"] for x in json.loads(prior_scored_path.read_text(encoding="utf-8"))["items"]}
    # Load latest ok trace per (eval_item_id, arm)
    traces = {}
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") == "ok":
                traces[(r["eval_item_id"], r["arm"])] = r

    jobs = sorted(traces.keys())
    if dry_run:
        abs_items = [sealed[eid] for eid in sorted({e for e, _ in jobs}) if sealed[eid].get("is_abstention")]
        max_ex_len = max((len(ex.get("text", "")) for it in abs_items for ex in (it.get("gold_session_excerpts") or [])), default=0)
        print(
            f"[DRY-RUN {name}] trials={len(jobs)}, items={len({e for e, _ in jobs})}, "
            f"abs_items={len(abs_items)}, stored_abs_excerpt_max_chars={max_ex_len}, "
            f"prompt_cap=4500 -> effective_abs_excerpt_cap={min(max_ex_len, 4500)} | out={out_path}"
        )
        return

    cli = client if client is not None else get_client()
    print(f"[{name}] Grading {len(jobs)} trials with {JUDGE_MODEL}...", flush=True)

    def _work(key):
        eid, arm = key
        sc, reason, cost = grade_one(sealed[eid], traces[key]["final_answer"], client=cli)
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
        "judge_rubric": "custom_arm_blinded_json_s60_4500char_abs",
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


def main():
    parser = argparse.ArgumentParser(
        description="Re-score LongMemEval slices with openai/gpt-4o-2024-08-06 using the custom arm-blinded JSON rubric."
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=DEFAULT_EVAL_ROOT,
        help="Root directory containing slice traces, sealed keys, and prior scored JSONs (default: $BIOFIELD_EVAL_ROOT).",
    )
    parser.add_argument(
        "--agent-dir",
        type=Path,
        default=DEFAULT_AGENT_DIR,
        help="Fallback Open Amity agent directory for .env OPENROUTER_API_KEY if env var is unset (default: $OPENAMITY_AGENT_DIR).",
    )
    parser.add_argument(
        "--slices",
        nargs="+",
        choices=["heldout_36", "heldout_60", "rep30", "all"],
        default=["all"],
        help="Slices to rescore (default: all -> heldout_36, heldout_60, rep30).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect slice inputs and _abs excerpt caps without making API calls.",
    )
    args = parser.parse_args()

    reg = slice_registry(args.eval_root)
    selected = ["heldout_36", "heldout_60", "rep30"] if "all" in args.slices else list(dict.fromkeys(args.slices))
    cli = None if args.dry_run else get_client(args.agent_dir)
    for skey in selected:
        name, tpath, spath, ppath, opath = reg[skey]
        run_slice(name, tpath, spath, ppath, opath, client=cli, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
