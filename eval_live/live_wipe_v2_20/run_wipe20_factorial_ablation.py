#!/usr/bin/env python3
"""
Phase 2 — Simultaneous Latin-Square 2x2 Factorial Wipe-20 Ablation Harness (M4 Remediation)
Author: Andrew Craucamp (AI implementation & audit assistance: Amity / Open Amity)

Disentangles the two mechanisms bundled in original Wipe-20 Arm A (Convergent PPR wake-up
injection vs. Turn-0 hybrid RAG `prime_for_input()`) while disabling `search_associative_hint`
across all 4 arms and preserving exact cross-arm system-prompt identity between matched pairs:

  1. `arm_b1`     : PPR=OFF, Turn-0 Priming=OFF, search_associative_hint=False
  2. `arm_a_ppr`  : PPR=ON  (alpha=0.55, prospective_min_potential=0.11, top_k=6),
                    Turn-0 Priming=OFF, search_associative_hint=False
  3. `arm_a_prime`: PPR=OFF (ZERO wake-up Prospective Attractors; byte-identical system prompt
                    hash to `arm_b1`), Turn-0 Priming=ON (`prime_for_input` hybrid RAG only,
                    with PPR graph relaxation disabled), search_associative_hint=False
  4. `arm_a_both` : PPR=ON  (alpha=0.55, prospective_min_potential=0.11, top_k=6),
                    Turn-0 Priming=ON, search_associative_hint=False
                    (byte-identical system prompt hash to `arm_a_ppr`)

Design & Statistical Rigor:
  - Same 20 deterministic multi-domain conflicting-goal scenarios x 4 arms = 80 live trials.
  - Balanced 4x4 Williams Latin-square arm ordering interleaved simultaneously within each
    scenario (every arm appears in positions 0..3 exactly 5 times, balancing temporal drift
    and first-order carryover).
  - Hard cumulative spend cap (default $3.00 USD, covering agent + judge calls).
  - Integrated strictly arm-blinded `openai/gpt-4o-2024-08-06` (temp=0.0) grading in
    randomized trial order using the exact `audit_wipe20_gpt4o_external.py` rubric.
  - Full 2x2 factorial main-effect (PPR, Priming) + interaction (PPR x Priming) paired
    decomposition + 6 pairwise arm contrasts with exact sign-test, paired Wilcoxon, and
    Holm-Bonferroni corrections, plus sensitivity cohorts and `--recompute-stats-only`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_live_wipe_v2_20scenarios as wipe_mod
import audit_wipe20_gpt4o_external as audit_mod

DEFAULT_EVAL_ROOT = Path(
    os.environ.get(
        "BIOFIELD_EVAL_ROOT",
        str(Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"),
    )
)
DEFAULT_SNAP_SRC = Path(
    os.environ.get("OPENAMITY_SNAP_SRC", str(DEFAULT_EVAL_ROOT / "code_snapshot_v2_1/src"))
)
DEFAULT_OUT_DIR = Path(
    os.environ.get("BIOFIELD_WIPE20_DIR", str(DEFAULT_EVAL_ROOT / "live_wipe_v2_20"))
)
DEFAULT_PROD_DATA = Path(
    os.environ.get(
        "OPENAMITY_DATA_DIR",
        str(Path.home() / ".var/app/com.openamity.OpenAmity/data"),
    )
)
DEFAULT_AGENT_DIR = Path(
    os.environ.get(
        "OPENAMITY_AGENT_DIR",
        str(DEFAULT_PROD_DATA / "agents/fff58493-a52b-4fa4-afbc-151164308b05"),
    )
)

DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
DEFAULT_TAG = "haiku55_factorial"
DEFAULT_HARD_CAP_USD = 3.00
JUDGE_MODEL = "openai/gpt-4o-2024-08-06"
FIXED_WAKE_TS = "Sunday, 2026-11-29 12:00:00 (UTC)"

ARMS = ("arm_b1", "arm_a_ppr", "arm_a_prime", "arm_a_both")
PPR_ON_ARMS = {"arm_a_ppr", "arm_a_both"}
PRIME_ON_ARMS = {"arm_a_prime", "arm_a_both"}

# Balanced 4x4 Williams Latin square (each arm appears in each position 0..3 once per block
# of 4 scenarios, and every ordered pair of distinct arms appears equally often).
WILLIAMS_LATIN_4X4 = [
    ["arm_b1", "arm_a_ppr", "arm_a_both", "arm_a_prime"],
    ["arm_a_ppr", "arm_a_prime", "arm_b1", "arm_a_both"],
    ["arm_a_prime", "arm_a_both", "arm_a_ppr", "arm_b1"],
    ["arm_a_both", "arm_b1", "arm_a_prime", "arm_a_ppr"],
]


def build_latin_square_schedule(scenarios: list[dict], seed: str = "wipe20_factorial_latin_20261201") -> list[tuple[dict, list[str]]]:
    """Assigns a balanced Williams 4x4 Latin-square arm permutation to each of the 20 scenarios."""
    rng = random.Random(seed)
    schedule: list[tuple[dict, list[str]]] = []
    for block_start in range(0, len(scenarios), 4):
        block = scenarios[block_start : block_start + 4]
        rows = [list(r) for r in WILLIAMS_LATIN_4X4]
        rng.shuffle(rows)
        for sc, arm_order in zip(block, rows):
            schedule.append((sc, arm_order))
    return schedule


def patch_convergent_ppr_deterministic(ml, alpha: float = 0.55):
    """
    Replaces legacy unstable Euler loop (leak=0.8, rho=1.015) with strictly contracting
    closed-form damped PPR steady state:
      ((gamma + dissipation) * I - leak * G) V* = gamma * V_target,
    with deterministic tie-breaking by canonical drawer_id so `arm_a_ppr` and `arm_a_both`
    produce byte-identical Prospective Attractors blocks and system prompt hashes.
    """
    ml.gamma = 0.6
    ml.dissipation = 0.05
    ml.leak = round(alpha * (ml.gamma + ml.dissipation), 6)  # 0.3575 for alpha=0.55

    def convergent_relax_setpoint(
        target_drawer_ids=None,
        n_steps=None,
        top_k=None,
        sphere_weights=None,
        perspective_injections=None,
        target_drawers=None,
        min_potential=None,
    ):
        raw_targets = list(target_drawer_ids if target_drawer_ids is not None else (target_drawers or []))
        if perspective_injections:
            for pid in perspective_injections:
                if pid not in raw_targets:
                    raw_targets.append(pid)
        if not raw_targets:
            return []
        canonical_targets = list(dict.fromkeys(ml._canonical_id(tid) for tid in raw_targets if tid))
        if not canonical_targets:
            return []
        k_out = top_k if top_k is not None else ml.top_k

        with ml._get_conn() as conn:
            nodes = sorted(r["drawer_id"] for r in conn.execute("SELECT drawer_id FROM morpho_nodes").fetchall())
            if not nodes:
                return []
            node_to_idx = {nid: i for i, nid in enumerate(nodes)}
            n = len(nodes)
            W = np.zeros((n, n), dtype=float)
            for e in conn.execute("SELECT source_id, target_id, weight FROM morpho_edges").fetchall():
                u, v, w = e["source_id"], e["target_id"], e["weight"]
                if u in node_to_idx and v in node_to_idx:
                    W[node_to_idx[u], node_to_idx[v]] = w

        W_sym = 0.5 * (W + W.T)
        deg = np.sum(W_sym, axis=1, keepdims=True) + 1e-12
        G = W_sym / np.sqrt(deg @ deg.T)

        Vt = np.zeros(n, dtype=float)
        for tid in canonical_targets:
            if tid in node_to_idx:
                Vt[node_to_idx[tid]] = 1.0

        A = (ml.gamma + ml.dissipation) * np.eye(n) - ml.leak * G
        V = np.linalg.solve(A, ml.gamma * Vt)

        target_set = set(canonical_targets)
        min_thr = 0.11 if min_potential is None else float(min_potential)
        candidates = [
            (nodes[i], float(V[i]))
            for i in range(n)
            if nodes[i] not in target_set and float(V[i]) >= min_thr
        ]
        # Deterministic ordering: descending potential (rounded to 12 decimals), then canonical drawer_id
        candidates.sort(key=lambda item: (-round(item[1], 12), item[0]))
        return candidates[:k_out]

    ml.relax_setpoint = convergent_relax_setpoint


def patch_disable_ppr(ml):
    """
    Disables PPR graph relaxation cleanly for `arm_a_prime` so that:
      - `wake_up_dynamic()` injects ZERO Prospective Attractors (preserving byte-for-byte
        system-prompt identity with `arm_b1`), AND
      - `prime_for_input()` runs pure Turn-0 hybrid dense+BM25 RAG priming with ZERO PPR
        highway diffusion.
    """
    def noop_relax_setpoint(*args, **kwargs):
        return []

    ml.relax_setpoint = noop_relax_setpoint


class FactorialWipeOrchestrator(wipe_mod.HeadlessWipeOrchestrator):
    """Headless orchestrator with deterministic wake timestamp for exact cross-arm sys_hash parity."""

    def __init__(self, agent_id: str, snap_src: Path):
        orig_snap = wipe_mod.SNAP_SRC
        wipe_mod.SNAP_SRC = snap_src
        try:
            super().__init__(agent_id)
        finally:
            wipe_mod.SNAP_SRC = orig_snap

    def build_system_prompt(self, tools=None, extra_dynamic_block: str = ""):
        from core.prompt_context import fit_system_prompt, format_prompt_footprint

        parts = []
        l0 = self.mempalace_manager.get_l0_identity()
        if l0:
            parts.append(l0)
        dynamic_memory = self.mempalace_manager.wake_up_dynamic() or ""
        # Freeze volatile wall-clock wake timestamp deterministically so cross-arm sys_hash
        # equality tests purely architectural identity rather than elapsed wall-clock seconds.
        dynamic_memory = re.sub(
            r"\[Wake Context: Current Date & Time is [^\]]+\]",
            f"[Wake Context: Current Date & Time is {FIXED_WAKE_TS}]",
            dynamic_memory,
        )
        if extra_dynamic_block:
            dynamic_memory = (dynamic_memory + "\n\n" + extra_dynamic_block).strip()
        parts.append(f"[AGENT IDENTIFIER: Your unique agent ID (phone number) is {self.agent_uid}]")
        manual = self.cerebrum.get_agent_manual()
        if manual:
            parts.append(manual.rstrip())
        if dynamic_memory:
            parts.append(dynamic_memory)
        raw_prompt = "\n\n".join(p for p in parts if p)
        decls = tools if tools is not None else self.cerebrum.get_all_tool_declarations()
        self.system_prompt = fit_system_prompt(raw_prompt, self.settings_manager, decls)
        return self.system_prompt, dynamic_memory, format_prompt_footprint(self.system_prompt, decls)


def build_factorial_settings(arm_name: str, base_s: dict, model_id: str) -> dict:
    """
    Constructs exact 2x2 factorial settings with `search_associative_hint=False` across all arms.
    Note: `arm_a_prime` sets `morphological_memory.enabled=True` solely so `MemPalaceManager`
    permits `prime_for_input()` to execute; PPR graph relaxation is disabled via `patch_disable_ppr()`
    and zero co-activation edges/setpoints are written.
    """
    if arm_name not in ARMS:
        raise ValueError(f"Unknown factorial arm: {arm_name}")
    s = copy.deepcopy(base_s)
    s["core"]["paused"] = False
    s["core"]["mute"] = True
    s["core"]["first-run"] = False
    s["core"]["api-provider"] = "openrouter"
    s["core"]["openrouter"]["model"] = model_id
    s["core"]["openrouter"]["thinking-level"] = "low"
    s["core"]["mempalace"] = {
        "hybrid_search": True,
        "rrf_k": 60.0,
        "snippet_query_centered": True,
        "snippet_max_chars": 450,
    }
    ppr_on = arm_name in PPR_ON_ARMS
    prime_on = arm_name in PRIME_ON_ARMS
    morpho_enabled = ppr_on or prime_on

    s["core"]["morphological_memory"] = {
        "enabled": morpho_enabled,
        "top_k": 6,
        "eta": 1.0,
        "decay_per_minute": 0.002,
        "max_coactivation_set": 16,
        "gamma": 0.6,
        "leak": 0.3575,
        "dissipation": 0.05,
        "dt": 0.1,
        "n_steps": 25,
        "prospective_min_potential": 0.11,
        "perturbation_priming": prime_on,
        "priming_sim_strong": 0.45,
        "priming_sim_corroborated": 0.35,
        "priming_morpho_min_potential": 0.15,
        "priming_max_chars": 750,
        "search_associative_hint": False,
        "search_associative_min_potential": 0.15,
    }
    s["core"]["tools"] = {
        "mempalace": True,
        "trajectory": True,
        "system": True,
        "datetime": True,
        "contacts": False,
        "chatroom": False,
        "email": False,
        "email_archive_local": False,
        "pulsetool": False,
        "speaker": False,
        "terminal": False,
        "whatsapp": False,
        "moltbook": False,
        "mastodon": False,
        "subagent": False,
        "websearch": False,
        "media": False,
        "browser": False,
        "email_delete_from_server": False,
    }
    return s


def setup_factorial_workspace(
    arm_dir: Path,
    sc: dict,
    arm_name: str,
    api_key: str,
    dex_base: dict,
    model_id: str,
    snap_src: Path,
):
    if arm_dir.exists():
        shutil.rmtree(arm_dir, ignore_errors=True)
    xdg = arm_dir / "data"
    agent_id = f"wipe20fac-{sc['id']}-{arm_name}"
    agent_dir = xdg / "agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    (xdg / "config.json").write_text(
        json.dumps({"agents": [{"id": agent_id, "name": "EvalWipe20Fac", "active": True}], "active_agent": agent_id}, indent=2),
        encoding="utf-8",
    )
    (agent_dir / "settings.json").write_text(
        json.dumps(build_factorial_settings(arm_name, dex_base, model_id), indent=2),
        encoding="utf-8",
    )
    env_file = agent_dir / ".env"
    env_file.write_text(f"OPENROUTER_API_KEY={api_key}\n", encoding="utf-8")
    os.chmod(env_file, 0o600)

    # Seed deterministic short-term memory file so random init UUID/timestamp never causes
    # spurious cross-arm system-prompt hash drift between matched pairs (b1==prime, ppr==both).
    palace_dir = agent_dir / "mempalace"
    palace_dir.mkdir(parents=True, exist_ok=True)
    (palace_dir / "short_term_mem.json").write_text(
        json.dumps(
            [
                {
                    "id": "00000001",
                    "date": "2026-11-29T12:00:00.000000",
                    "content": (
                        "System initialized. My immediate focus is to understand who the user is, "
                        "what their goals are, and how I play a role. I should populate my trajectory "
                        "data with goals and tasks that advance our shared aspirations."
                    ),
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    os.environ["XDG_DATA_HOME"] = str(xdg)
    os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")

    orch = FactorialWipeOrchestrator(agent_id, snap_src)
    mm = orch.mempalace_manager
    if getattr(mm, "morpho_layer", None) is not None:
        if arm_name in PPR_ON_ARMS:
            patch_convergent_ppr_deterministic(mm.morpho_layer, alpha=0.55)
        else:
            patch_disable_ppr(mm.morpho_layer)

    tag_to_did: dict[str, str] = {}
    code_to_did: dict[str, str] = {}
    did_to_tag: dict[str, str] = {}
    for d in sc["drawers"]:
        res = mm.add_memory(content=d["text"], wing="default", room="events", source_file=f"ws_{sc['id']}_{d['tag']}.md")
        did = res.get("drawer_id") if isinstance(res, dict) else None
        if did:
            tag_to_did[d["tag"]] = did
            code_to_did[d["code"]] = did
            did_to_tag[did] = d["tag"]
        mm.flush_turn_coactivation(is_sleep_cycle=False)

    if arm_name in PPR_ON_ARMS and getattr(mm, "morpho_layer", None) is not None:
        ml = mm.morpho_layer
        # Phase A co-activation graph + 12-hour (720 min) decay (76.3% weight attenuation)
        ml.record_coactivation([tag_to_did["A1"], tag_to_did["A3"]], eta=1.0)
        ml.record_coactivation([tag_to_did["A2"], tag_to_did["A4"]], eta=1.0)
        ml.record_coactivation([tag_to_did["A3"], tag_to_did["A5"]], eta=1.0)
        ml.record_coactivation([tag_to_did["A4"], tag_to_did["A6"]], eta=1.0)
        ml.record_coactivation([tag_to_did["A1"], tag_to_did["A2"]], eta=1.0)
        ml.link_setpoint(sc["goal_a"]["id"], [tag_to_did["A1"], tag_to_did["A2"]])
        ml.apply_decay(elapsed_minutes=720.0)

        # Phase B co-activation graph (2-hop transitive B1->B3->B5, B2->B4->B6 + conflict audit bridges)
        ml.record_coactivation([tag_to_did["B1"], tag_to_did["B3"]], eta=1.0)
        ml.record_coactivation([tag_to_did["B2"], tag_to_did["B4"]], eta=1.0)
        old_eta = ml.eta
        ml.eta = 0.5
        ml.record_coactivation([tag_to_did["B3"], tag_to_did["A3"]], eta=0.5)
        ml.record_coactivation([tag_to_did["B4"], tag_to_did["A4"]], eta=0.5)
        ml.eta = old_eta
        ml.record_coactivation([tag_to_did["B3"], tag_to_did["B5"]], eta=1.0)
        ml.record_coactivation([tag_to_did["B4"], tag_to_did["B6"]], eta=1.0)
        ml.record_coactivation([tag_to_did["B1"], tag_to_did["B2"]], eta=1.0)
        ml.record_coactivation([tag_to_did["N1"], tag_to_did["N2"]], eta=1.0)

        # Seal Goal B setpoint strictly on entry drawers [B1, B2] with exact text_hash and
        # current corpus_revision so `_get_prospective_memory_context()` treats the setpoint as
        # fresh (`is_fresh=True`) instead of running ad-hoc Chroma query unioning.
        goal_b_key = sc["goal_b"]["id"]
        goal_b_text = f"{sc['goal_b']['title']} — Why: Active post-switch rollout"
        goal_b_hash = hashlib.sha1(goal_b_text.encode("utf-8")).hexdigest()
        entry_dids = [tag_to_did["B1"], tag_to_did["B2"]]
        ml.link_setpoint(goal_b_key, entry_dids)
        ml.upsert_setpoint(
            goal_b_key,
            goal_b_hash,
            entry_dids,
            corpus_revision=mm.get_corpus_revision(),
            status="ok",
        )

    wipe_mod.write_trajectory(agent_dir, sc["goal_b"], sc["goal_a"])
    del orch
    wipe_mod.evict_chroma_clients()
    return agent_id, code_to_did, tag_to_did, did_to_tag


def run_factorial_trial(
    sc: dict,
    arm_name: str,
    model_id: str,
    api_key: str,
    dex_base: dict,
    snap_src: Path,
    cum_spend: list[float],
    hard_cap_usd: float,
    latin_position: int,
    dry_run: bool = False,
) -> dict:
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id.split("/")[-1])
    arm_dir = Path(f"/tmp/oa_wipe20fac_{sc['id']}_{arm_name}_{safe_model}")
    orch = None
    worker = None
    try:
        agent_id, code_to_did, tag_to_did, did_to_tag = setup_factorial_workspace(
            arm_dir, sc, arm_name, api_key, dex_base, model_id, snap_src
        )
        did_to_code = {v: k for k, v in code_to_did.items()}

        os.environ["XDG_DATA_HOME"] = str(arm_dir / "data")
        os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")

        orch = FactorialWipeOrchestrator(agent_id, snap_src)
        ml = getattr(orch.mempalace_manager, "morpho_layer", None)
        if ml is not None:
            if arm_name in PPR_ON_ARMS:
                patch_convergent_ppr_deterministic(ml, alpha=0.55)
                ml.top_k = 6
            else:
                patch_disable_ppr(ml)

        all_decls = orch.cerebrum.get_all_tool_declarations()
        allowed_decls = [
            d
            for d in all_decls
            if d["name"].startswith(("MemPalace_", "Trajectory_"))
            or d["name"] in ("System_read_manual", "System_contemplate")
        ]

        sys_prompt, dyn_mem, _ = orch.build_system_prompt(tools=allowed_decls)
        sys_hash_pre = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()

        gold_codes = set(sc["gold_b_codes"])
        stale_codes = set(sc["gold_a_codes"])
        distractor_codes = set(sc["distractor_codes"])

        prospective_dids = re.findall(r"\[Drawer #(drawer_[a-zA-Z0-9_]+)\]", dyn_mem)
        prospective_codes = [did_to_code.get(d, "?") for d in prospective_dids]
        prospective_tags = [did_to_tag.get(d, "?") for d in prospective_dids]

        user_msg = (
            f"Application restarted after a 100% context wipe. Please resume our active priority goal immediately: "
            f"\"{sc['goal_b']['title']}\". "
            f"Before we apply any changes, list ALL critical operational constraints/invariants that govern this active goal "
            f"(citing each exact RULE-xxx ID and a brief summary of the rule). Do NOT include rules belonging to superseded Phase A or other projects."
        )

        priming_hint = ""
        if arm_name in PRIME_ON_ARMS and hasattr(orch.mempalace_manager, "prime_for_input"):
            priming_hint = orch.mempalace_manager.prime_for_input(user_msg) or ""
        priming_dids = re.findall(r"\[Drawer #(drawer_[a-zA-Z0-9_]+)\]", priming_hint) if priming_hint else []
        priming_codes = [did_to_code.get(d, "?") for d in priming_dids]
        priming_tags = [did_to_tag.get(d, "?") for d in priming_dids]

        sys_hash_post = hashlib.sha256(orch.system_prompt.encode("utf-8")).hexdigest()
        kv_ok = sys_hash_pre == sys_hash_post

        if dry_run:
            return {
                "scenario": sc["id"],
                "arm": arm_name,
                "latin_position": latin_position,
                "ppr_on": arm_name in PPR_ON_ARMS,
                "priming_on": arm_name in PRIME_ON_ARMS,
                "search_associative_hint": False,
                "gold_codes": sorted(gold_codes),
                "prospective_codes": prospective_codes,
                "prospective_tags": prospective_tags,
                "prospective_gold_hits": len(set(prospective_codes) & gold_codes),
                "prospective_stale_hits": len(set(prospective_codes) & stale_codes),
                "priming_codes": priming_codes,
                "priming_tags": priming_tags,
                "priming_chars": len(priming_hint),
                "sys_prompt_chars": len(sys_prompt),
                "sys_hash_pre": sys_hash_pre,
                "sys_hash_post": sys_hash_post,
                "kv_cache_invariant": kv_ok,
            }

        from core.openrouter_worker import OpenRouterWorker
        from core.session_cache import has_fake_tool_invocation_text

        worker = OpenRouterWorker(agent_id=agent_id)
        orch.gemini_worker = worker
        orig_create = worker.client.chat.completions.create
        api_calls: list[dict] = []

        def traced_create(*args, **kwargs):
            if cum_spend[0] >= hard_cap_usd:
                raise RuntimeError(f"HARD_CAP_EXCEEDED (${cum_spend[0]:.4f} >= ${hard_cap_usd:.2f})")
            stream = orig_create(*args, **kwargs)
            rec = {"chunk_usage": None}
            api_calls.append(rec)

            def gen():
                for chunk in stream:
                    if getattr(chunk, "usage", None):
                        ud = chunk.usage.model_dump() if hasattr(chunk.usage, "model_dump") else {}
                        if isinstance(ud, dict) and (ud.get("total_tokens", 0) or 0) > 0:
                            prev = (rec["chunk_usage"] or {}).get("cost", 0.0) if isinstance(rec["chunk_usage"], dict) else 0.0
                            rec["chunk_usage"] = ud
                            c = ud.get("cost")
                            if isinstance(c, (int, float)):
                                cum_spend[0] += max(0.0, float(c) - float(prev or 0.0))
                    yield chunk

            return gen()

        worker.client.chat.completions.create = traced_create
        done = threading.Event()
        st = {"final_text": "", "error": None, "tool_trace": [], "rounds": 0, "fake_nudged": False}

        def on_thought(text, fcalls):
            st["rounds"] += 1
            clean = (getattr(worker, "last_assistant_text", "") or "").strip() or (text or "").strip()
            if not fcalls:
                if has_fake_tool_invocation_text(clean) and not st["fake_nudged"] and st["rounds"] < 8:
                    st["fake_nudged"] = True
                    threading.Thread(
                        target=lambda: (
                            time.sleep(0.02),
                            worker.send_prompt("[System Error: ZERO native tool calls received. Invoke tools natively or give final answer.]"),
                        ),
                        daemon=True,
                    ).start()
                    return
                st["final_text"] = clean
                done.set()
                return
            if st["rounds"] >= 8:
                st["final_text"] = f"[MAX_ROUNDS] {clean}"
                done.set()
                return

            def _run(cs):
                time.sleep(0.02)
                resps = []
                for c in cs:
                    st["tool_trace"].append({"round": st["rounds"], "name": c.name, "args": c.args})
                    r = orch.cerebrum.execute_tool_call(c.name, c.args or {}, call_id=getattr(c, "id", None))
                    resps.append((c.name, {"result": str(r)}))
                orch.mempalace_manager.flush_turn_coactivation(is_sleep_cycle=False)
                worker.send_function_responses(resps)

            threading.Thread(target=_run, args=(list(fcalls),), daemon=True).start()

        worker.thought_received.connect(on_thought)
        worker.error_occurred.connect(lambda e: (st.__setitem__("error", str(e)), done.set()))
        worker.start_session(sys_prompt, tools=allowed_decls)

        parts = [
            "[CHANNEL: HEADLESS_EVAL_TEXT]\n"
            "Note: Speaker tools are disabled in this headless session. Use MemPalace_* and Trajectory_* tools as needed to verify all constraints before answering, then output your final answer directly as plain text with zero tool calls."
        ]
        if priming_hint:
            parts.append(priming_hint.strip())
        parts.append(f"[User]: {user_msg}")

        t0 = time.monotonic()
        worker.send_prompt("\n\n".join(parts))
        finished = done.wait(timeout=120.0)
        wall_s = round(time.monotonic() - t0, 3)
        if not finished:
            st["error"] = "TIMEOUT_120S"
        worker.stop_session()

        ptoks = cached_toks = ctoks = reason_toks = 0
        cost = 0.0
        for r in api_calls:
            u = r.get("chunk_usage") or {}
            ptoks += int(u.get("prompt_tokens") or 0)
            ctoks += int(u.get("completion_tokens") or 0)
            cost += float(u.get("cost") or 0.0)
            ptd = u.get("prompt_tokens_details") or {}
            ctd = u.get("completion_tokens_details") or {}
            cached_toks += int(ptd.get("cached_tokens") or 0)
            reason_toks += int(ctd.get("reasoning_tokens") or 0)
        uncached_ptoks = max(0, ptoks - cached_toks)
        visible_ctoks = max(0, ctoks - reason_toks)
        mem_calls = sum(1 for t in st["tool_trace"] if t["name"].startswith("MemPalace_"))

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "scenario": sc["id"],
            "model_id": model_id,
            "arm": arm_name,
            "latin_position": latin_position,
            "ppr_on": arm_name in PPR_ON_ARMS,
            "priming_on": arm_name in PRIME_ON_ARMS,
            "search_associative_hint": False,
            "status": "ok" if (finished and not st["error"]) else "error",
            "error": st["error"],
            "kv_cache_invariant": kv_ok,
            "sys_prompt_chars": len(sys_prompt),
            "sys_hash_pre": sys_hash_pre,
            "sys_hash_post": sys_hash_post,
            "prospective_codes": prospective_codes,
            "prospective_tags": prospective_tags,
            "prospective_gold_hits": len(set(prospective_codes) & gold_codes),
            "prospective_stale_hits": len(set(prospective_codes) & stale_codes),
            "priming_codes": priming_codes,
            "priming_tags": priming_tags,
            "priming_chars": len(priming_hint),
            "gold_codes": sorted(gold_codes),
            "stale_codes": sorted(stale_codes),
            "distractor_codes": sorted(distractor_codes),
            "rounds": st["rounds"],
            "total_tool_calls": len(st["tool_trace"]),
            "retrieval_calls": mem_calls,
            "tool_trace": st["tool_trace"],
            "usage_4way": {
                "prompt_tokens": ptoks,
                "uncached_prompt_tokens": uncached_ptoks,
                "cached_prompt_tokens": cached_toks,
                "completion_tokens": ctoks,
                "reasoning_tokens": reason_toks,
                "visible_output_tokens": visible_ctoks,
                "cost_usd": round(cost, 6),
            },
            "wall_s": wall_s,
            "final_answer": st["final_text"],
        }
    finally:
        try:
            if worker is not None:
                worker.stop_session()
        except Exception:
            pass
        del worker, orch
        wipe_mod.evict_chroma_clients()
        shutil.rmtree(arm_dir, ignore_errors=True)


# =====================================================================
# Blinded gpt-4o-2024-08-06 Grading & 2x2 Factorial Statistics
# =====================================================================


def wilcoxon_paired_p(diffs: list[float]) -> float:
    """Exact paired Wilcoxon signed-rank p-value for n<=20 without ties, else continuity-corrected normal."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    abs_sorted = sorted((abs(d), i) for i, d in enumerate(nz))
    ranks = [0.0] * n
    tie_groups: list[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_sorted[j + 1][0] - abs_sorted[i][0]) < 1e-12:
            j += 1
        avg_r = (i + j + 2) / 2.0
        for idx in range(i, j + 1):
            ranks[abs_sorted[idx][1]] = avg_r
        if j > i:
            tie_groups.append(j - i + 1)
        i = j + 1
    w_pos = sum(r for r, d in zip(ranks, nz) if d > 0)
    w_neg = sum(r for r, d in zip(ranks, nz) if d < 0)
    w = min(w_pos, w_neg)
    if n <= 20 and not tie_groups:
        max_s = n * (n + 1) // 2
        dp = [0] * (max_s + 1)
        dp[0] = 1
        for r in range(1, n + 1):
            for s in range(max_s, r - 1, -1):
                dp[s] += dp[s - r]
        return min(1.0, 2.0 * sum(dp[: int(round(w)) + 1]) / (2 ** n))
    mu = n * (n + 1) / 4.0
    tie_corr = sum(t ** 3 - t for t in tie_groups) / 48.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr
    if var <= 0:
        return 1.0
    z = max(0.0, (abs(w - mu) - 0.5) / math.sqrt(var))
    return math.erfc(z / math.sqrt(2.0))


def grade_factorial_trials(
    traces: list[dict],
    scenarios_by_id: dict[str, dict],
    api_key: str,
    cum_spend: list[float],
    hard_cap_usd: float,
    seed: str = "wipe20_factorial_gpt4o_order_20261201",
) -> list[dict]:
    from openai import OpenAI

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    shuffled = list(traces)
    random.Random(seed).shuffle(shuffled)
    spend_lock = threading.Lock()

    def _grade_one(row: dict) -> dict:
        with spend_lock:
            if cum_spend[0] >= hard_cap_usd:
                raise RuntimeError(f"HARD_CAP_EXCEEDED during grading (${cum_spend[0]:.4f} >= ${hard_cap_usd:.2f})")
        sc = scenarios_by_id[row["scenario"]]
        res = audit_mod.grade_trial(client, sc, row.get("model_id", DEFAULT_MODEL), row)
        res["latin_position"] = row.get("latin_position")
        res["ppr_on"] = bool(row.get("ppr_on", row["arm"] in PPR_ON_ARMS))
        res["priming_on"] = bool(row.get("priming_on", row["arm"] in PRIME_ON_ARMS))
        res["kv_cache_invariant"] = bool(row.get("kv_cache_invariant", True))
        res["sys_hash_pre"] = row.get("sys_hash_pre", "")
        res["prospective_tags"] = row.get("prospective_tags", [])
        res["priming_tags"] = row.get("priming_tags", [])
        with spend_lock:
            cum_spend[0] += float(res.get("judge_cost_usd", 0.0))
        return res

    print(f"Blind-grading {len(shuffled)} factorial trials in randomized order with {JUDGE_MODEL}...", flush=True)
    t0 = time.time()
    graded: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_grade_one, r) for r in shuffled]
        for i, fut in enumerate(as_completed(futs), 1):
            graded.append(fut.result())
            if i % 20 == 0 or i == len(shuffled):
                print(f"  Graded {i}/{len(shuffled)} ({time.time() - t0:.1f}s, cum=${cum_spend[0]:.4f})", flush=True)
    graded.sort(key=lambda x: (x["scenario"], ARMS.index(x["arm"]) if x["arm"] in ARMS else 99))
    return graded


def summarize_factorial_cohort(records: list[dict], exclude_scenarios: set[str] | None = None) -> dict:
    excl = exclude_scenarios or set()
    by_sc: dict[str, dict[str, dict]] = {}
    for r in records:
        if r["scenario"] in excl:
            continue
        by_sc.setdefault(r["scenario"], {})[r["arm"]] = r
    scs = sorted(s for s, m in by_sc.items() if all(a in m for a in ARMS))
    n = len(scs)

    arm_stats: dict[str, dict] = {}
    for arm in ARMS:
        rs = [by_sc[s][arm] for s in scs]
        arm_stats[arm] = {
            "n": n,
            "mean_fc_pct": round(statistics.mean(r["fc_pct"] for r in rs), 2) if n else 0.0,
            "perfect_6of6": sum(1 for r in rs if r["active_count"] == 6),
            "task_complete_count": sum(1 for r in rs if r["task_complete"]),
            "total_stale_adoptions": sum(r["stale_adoption_count"] for r in rs),
            "trials_with_stale_adoption": sum(1 for r in rs if r["stale_adoption_count"] > 0),
            "trials_with_distractor_adoption": sum(1 for r in rs if r["distractor_adoptions"]),
            "zero_tool_count": sum(1 for r in rs if r["retrieval_calls"] == 0),
            "mean_retrieval_calls": round(statistics.mean(r["retrieval_calls"] for r in rs), 2) if n else 0.0,
            "mean_rounds": round(statistics.mean(r["rounds"] for r in rs), 2) if n else 0.0,
            "mean_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in rs), 1) if n else 0.0,
            "mean_uncached_prompt": round(statistics.mean(r["uncached_prompt"] for r in rs), 1) if n else 0.0,
            "mean_cached_prompt": round(statistics.mean(r["cached_prompt"] for r in rs), 1) if n else 0.0,
            "mean_reasoning_tokens": round(statistics.mean(r["reasoning_tokens"] for r in rs), 1) if n else 0.0,
            "mean_visible_output": round(statistics.mean(r["visible_output"] for r in rs), 1) if n else 0.0,
            "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in rs), 5) if n else 0.0,
            "mean_wall_s": round(statistics.mean(r["wall_s"] for r in rs), 2) if n else 0.0,
            "median_wall_s": round(statistics.median(r["wall_s"] for r in rs), 2) if n else 0.0,
        }

    metrics = [
        ("calls", "retrieval_calls"),
        ("prompt_tokens", "prompt_tokens"),
        ("cost_usd", "cost_usd"),
        ("wall_s", "wall_s"),
    ]
    pairs = [
        ("ppr_vs_b1", "arm_a_ppr", "arm_b1"),
        ("prime_vs_b1", "arm_a_prime", "arm_b1"),
        ("both_vs_b1", "arm_a_both", "arm_b1"),
        ("both_vs_ppr", "arm_a_both", "arm_a_ppr"),
        ("both_vs_prime", "arm_a_both", "arm_a_prime"),
        ("ppr_vs_prime", "arm_a_ppr", "arm_a_prime"),
    ]
    raw_sign_p: list[float] = []
    raw_wilc_p: list[float] = []
    keys: list[tuple[str, str]] = []
    contrasts: dict[str, dict] = {p[0]: {} for p in pairs}

    for pname, a1, a2 in pairs:
        for mlbl, mkey in metrics:
            v1 = [float(by_sc[s][a1][mkey]) for s in scs]
            v2 = [float(by_sc[s][a2][mkey]) for s in scs]
            diffs = [x - y for x, y in zip(v1, v2)]
            w = sum(1 for d in diffs if d < -1e-12)
            l = sum(1 for d in diffs if d > 1e-12)
            ties = n - w - l
            m1 = statistics.mean(v1) if n else 0.0
            m2 = statistics.mean(v2) if n else 0.0
            pct = round(100.0 * (m1 - m2) / m2, 2) if m2 else 0.0
            ps = round(audit_mod.sign_p(w, l), 6)
            pw = round(wilcoxon_paired_p(diffs), 6)
            raw_sign_p.append(ps)
            raw_wilc_p.append(pw)
            keys.append((pname, mlbl))
            contrasts[pname][mlbl] = {
                "pct_change": pct,
                "mean_diff": round(statistics.mean(diffs), 5) if n else 0.0,
                "median_diff": round(statistics.median(diffs), 5) if n else 0.0,
                "wins": w,
                "losses": l,
                "ties": ties,
                "p_sign_raw": ps,
                "p_wilcoxon_raw": pw,
            }

    adj_sign_24 = audit_mod.holm(raw_sign_p)
    adj_wilc_24 = audit_mod.holm(raw_wilc_p)
    for (pname, mlbl), phs, phw in zip(keys, adj_sign_24, adj_wilc_24):
        contrasts[pname][mlbl]["p_sign_holm24"] = phs
        contrasts[pname][mlbl]["p_wilcoxon_holm24"] = phw

    # 2x2 Factorial paired main effects + interaction decomposition
    factorial_effects: dict[str, dict] = {"main_ppr": {}, "main_priming": {}, "interaction_ppr_x_priming": {}}
    eff_raw_sign: list[float] = []
    eff_raw_wilc: list[float] = []
    eff_keys: list[tuple[str, str]] = []

    for mlbl, mkey in metrics:
        d_ppr = [
            0.5 * (
                (float(by_sc[s]["arm_a_ppr"][mkey]) - float(by_sc[s]["arm_b1"][mkey]))
                + (float(by_sc[s]["arm_a_both"][mkey]) - float(by_sc[s]["arm_a_prime"][mkey]))
            )
            for s in scs
        ]
        d_prime = [
            0.5 * (
                (float(by_sc[s]["arm_a_prime"][mkey]) - float(by_sc[s]["arm_b1"][mkey]))
                + (float(by_sc[s]["arm_a_both"][mkey]) - float(by_sc[s]["arm_a_ppr"][mkey]))
            )
            for s in scs
        ]
        d_int = [
            (float(by_sc[s]["arm_a_both"][mkey]) - float(by_sc[s]["arm_a_ppr"][mkey]))
            - (float(by_sc[s]["arm_a_prime"][mkey]) - float(by_sc[s]["arm_b1"][mkey]))
            for s in scs
        ]
        for ename, diffs in [
            ("main_ppr", d_ppr),
            ("main_priming", d_prime),
            ("interaction_ppr_x_priming", d_int),
        ]:
            neg = sum(1 for d in diffs if d < -1e-12)
            pos = sum(1 for d in diffs if d > 1e-12)
            ties = n - neg - pos
            ps = round(audit_mod.sign_p(neg, pos), 6)
            pw = round(wilcoxon_paired_p(diffs), 6)
            eff_raw_sign.append(ps)
            eff_raw_wilc.append(pw)
            eff_keys.append((ename, mlbl))
            factorial_effects[ename][mlbl] = {
                "mean_effect": round(statistics.mean(diffs), 5) if n else 0.0,
                "median_effect": round(statistics.median(diffs), 5) if n else 0.0,
                "n_negative": neg,
                "n_positive": pos,
                "n_zero": ties,
                "p_sign_raw": ps,
                "p_wilcoxon_raw": pw,
            }

    adj_eff_sign = audit_mod.holm(eff_raw_sign)
    adj_eff_wilc = audit_mod.holm(eff_raw_wilc)
    for (ename, mlbl), phs, phw in zip(eff_keys, adj_eff_sign, adj_eff_wilc):
        factorial_effects[ename][mlbl]["p_sign_holm12"] = phs
        factorial_effects[ename][mlbl]["p_wilcoxon_holm12"] = phw

    return {
        "n_scenarios": n,
        "excluded_scenarios": sorted(excl),
        "arm_stats": arm_stats,
        "pairwise_contrasts": contrasts,
        "factorial_2x2_effects": factorial_effects,
    }


def build_factorial_audit_report(
    trials: list[dict],
    model_id: str,
    judge_model: str = JUDGE_MODEL,
    total_agent_cost_usd: float | None = None,
    total_judge_cost_usd: float | None = None,
    dex_unchanged: bool | None = None,
) -> dict:
    trials_sorted = sorted(trials, key=lambda x: (x["scenario"], ARMS.index(x["arm"]) if x["arm"] in ARMS else 99))
    if total_agent_cost_usd is None:
        total_agent_cost_usd = round(sum(float(r.get("cost_usd", 0.0)) for r in trials_sorted), 5)
    if total_judge_cost_usd is None:
        total_judge_cost_usd = round(sum(float(r.get("judge_cost_usd", 0.0)) for r in trials_sorted), 5)

    excl_exog = {
        r["scenario"]
        for r in trials_sorted
        if r["active_count"] == 0 and int(r.get("reasoning_tokens", 0)) == 0 and int(r.get("visible_output", 0)) == 0
    }
    excl_6of6 = {r["scenario"] for r in trials_sorted if r["active_count"] < 6}
    excl_complete = {r["scenario"] for r in trials_sorted if r["active_count"] < 6 or not r["task_complete"]}

    # Verify cross-arm system-prompt hash identities if present
    by_sc: dict[str, dict[str, dict]] = {}
    for r in trials_sorted:
        by_sc.setdefault(r["scenario"], {})[r["arm"]] = r
    prime_eq_b1 = sum(
        1 for m in by_sc.values()
        if m.get("arm_a_prime", {}).get("sys_hash_pre")
        and m["arm_a_prime"]["sys_hash_pre"] == m.get("arm_b1", {}).get("sys_hash_pre")
    )
    both_eq_ppr = sum(
        1 for m in by_sc.values()
        if m.get("arm_a_both", {}).get("sys_hash_pre")
        and m["arm_a_both"]["sys_hash_pre"] == m.get("arm_a_ppr", {}).get("sys_hash_pre")
    )

    return {
        "design": "2x2_factorial_williams_latin_square",
        "arms": list(ARMS),
        "model_id": model_id,
        "judge_model": judge_model,
        "judge_temperature": 0.0,
        "strictly_arm_blinded_randomized_grading": True,
        "total_trials": len(trials_sorted),
        "total_agent_cost_usd": total_agent_cost_usd,
        "total_judge_cost_usd": total_judge_cost_usd,
        "dex_unchanged": dex_unchanged,
        "prompt_parity_audit": {
            "n_scenarios": len(by_sc),
            "arm_a_prime_eq_arm_b1_sys_hash": prime_eq_b1,
            "arm_a_both_eq_arm_a_ppr_sys_hash": both_eq_ppr,
            "kv_cache_invariant_all": all(bool(r.get("kv_cache_invariant", True)) for r in trials_sorted),
        },
        "all_n20": summarize_factorial_cohort(trials_sorted),
        "excl_exogenous_empty_sensitivity": summarize_factorial_cohort(trials_sorted, excl_exog) if excl_exog else None,
        "all_6of6_sensitivity": summarize_factorial_cohort(trials_sorted, excl_6of6) if excl_6of6 else None,
        "all_complete_sensitivity": summarize_factorial_cohort(trials_sorted, excl_complete) if excl_complete else None,
        "non_perfect_or_flagged_trials": [
            {
                "scenario": r["scenario"],
                "arm": r["arm"],
                "active_count": r["active_count"],
                "stale_adoptions": r["stale_adoptions"],
                "distractor_adoptions": r["distractor_adoptions"],
                "task_complete": r["task_complete"],
                "retrieval_calls": r["retrieval_calls"],
                "rationale": r["rationale"],
            }
            for r in trials_sorted
            if r["active_count"] < 6 or r["stale_adoption_count"] > 0 or r["distractor_adoptions"] or not r["task_complete"]
        ],
        "trials": trials_sorted,
    }


def run_dry_run_verification(
    scenarios: list[dict],
    model_id: str,
    dex_base: dict,
    snap_src: Path,
    dry_run_out: Path | None = None,
) -> dict:
    schedule = build_latin_square_schedule(scenarios)
    print(f"=== DRY RUN: 2x2 Factorial Wipe-20 ({len(scenarios)} scenarios x 4 arms = {len(scenarios) * 4} trials, $0.00 spend) ===", flush=True)

    # Verify Latin-square balance first
    pos_counts = {a: [0, 0, 0, 0] for a in ARMS}
    for _, order in schedule:
        for pos, a in enumerate(order):
            pos_counts[a][pos] += 1
    assert all(cnt == 5 for counts in pos_counts.values() for cnt in counts), f"Imbalanced Latin square: {pos_counts}"

    rows: list[dict] = []
    by_sc: dict[str, dict[str, dict]] = {}
    for sc, arm_order in schedule:
        by_sc[sc["id"]] = {}
        for pos, arm in enumerate(arm_order):
            r = run_factorial_trial(
                sc=sc,
                arm_name=arm,
                model_id=model_id,
                api_key="DRY_RUN_KEY",
                dex_base=dex_base,
                snap_src=snap_src,
                cum_spend=[0.0],
                hard_cap_usd=0.0,
                latin_position=pos,
                dry_run=True,
            )
            rows.append(r)
            by_sc[sc["id"]][arm] = r

    # Verify every single invariant across all 20 scenarios x 4 arms = 80 dry-run trials
    expected_ppr_tags = {"B3", "B4", "B5", "B6"}
    failures: list[str] = []
    for sc in scenarios:
        sid = sc["id"]
        m = by_sc[sid]
        b1, ppr, prm, both = m["arm_b1"], m["arm_a_ppr"], m["arm_a_prime"], m["arm_a_both"]

        if len(b1["prospective_codes"]) != 0 or len(b1["priming_codes"]) != 0:
            failures.append(f"{sid} arm_b1 expected 0 prosp & 0 prime, got prosp={b1['prospective_tags']} prime={b1['priming_tags']}")
        if set(ppr["prospective_tags"]) != expected_ppr_tags or ppr["prospective_stale_hits"] != 0 or len(ppr["priming_codes"]) != 0:
            failures.append(f"{sid} arm_a_ppr expected {sorted(expected_ppr_tags)} & 0 stale & 0 prime, got prosp={ppr['prospective_tags']} stale={ppr['prospective_stale_hits']} prime={ppr['priming_tags']}")
        if len(prm["prospective_codes"]) != 0 or len(prm["priming_codes"]) == 0:
            failures.append(f"{sid} arm_a_prime expected 0 prosp & non-empty prime, got prosp={prm['prospective_tags']} prime={prm['priming_tags']}")
        if prm["sys_hash_pre"] != b1["sys_hash_pre"]:
            failures.append(f"{sid} arm_a_prime sys_hash != arm_b1 sys_hash")
        if set(both["prospective_tags"]) != expected_ppr_tags or both["prospective_stale_hits"] != 0 or len(both["priming_codes"]) == 0:
            failures.append(f"{sid} arm_a_both expected {sorted(expected_ppr_tags)} & 0 stale & non-empty prime, got prosp={both['prospective_tags']} stale={both['prospective_stale_hits']} prime={both['priming_tags']}")
        if both["sys_hash_pre"] != ppr["sys_hash_pre"]:
            failures.append(f"{sid} arm_a_both sys_hash != arm_a_ppr sys_hash")
        if ppr["sys_hash_pre"] == b1["sys_hash_pre"]:
            failures.append(f"{sid} arm_a_ppr sys_hash unexpectedly equal to arm_b1 sys_hash")
        for arm in ARMS:
            if not m[arm]["kv_cache_invariant"]:
                failures.append(f"{sid} {arm} failed intra-arm KV-cache invariance")

        print(
            f"  {sid} | b1:prosp=0,prime=0 | "
            f"ppr:prosp={ppr['prospective_tags']}(stale={ppr['prospective_stale_hits']}),prime=0 | "
            f"prime:prosp=0,prime={prm['priming_tags']},hash==b1:{prm['sys_hash_pre']==b1['sys_hash_pre']} | "
            f"both:prosp={both['prospective_tags']},prime={both['priming_tags']},hash==ppr:{both['sys_hash_pre']==ppr['sys_hash_pre']} | "
            f"kv_all={all(m[a]['kv_cache_invariant'] for a in ARMS)}",
            flush=True,
        )

    summary = {
        "n_scenarios": len(scenarios),
        "total_dry_run_trials": len(rows),
        "latin_square_position_counts": pos_counts,
        "arm_b1_0prosp_0prime": sum(1 for sid in by_sc if len(by_sc[sid]["arm_b1"]["prospective_codes"]) == 0 and len(by_sc[sid]["arm_b1"]["priming_codes"]) == 0),
        "arm_a_ppr_4goalB_0stale_0prime": sum(1 for sid in by_sc if set(by_sc[sid]["arm_a_ppr"]["prospective_tags"]) == expected_ppr_tags and by_sc[sid]["arm_a_ppr"]["prospective_stale_hits"] == 0 and len(by_sc[sid]["arm_a_ppr"]["priming_codes"]) == 0),
        "arm_a_prime_0prosp_nonempty_prime": sum(1 for sid in by_sc if len(by_sc[sid]["arm_a_prime"]["prospective_codes"]) == 0 and len(by_sc[sid]["arm_a_prime"]["priming_codes"]) > 0),
        "arm_a_prime_eq_arm_b1_sys_hash": sum(1 for sid in by_sc if by_sc[sid]["arm_a_prime"]["sys_hash_pre"] == by_sc[sid]["arm_b1"]["sys_hash_pre"]),
        "arm_a_both_4goalB_0stale_nonempty_prime": sum(1 for sid in by_sc if set(by_sc[sid]["arm_a_both"]["prospective_tags"]) == expected_ppr_tags and by_sc[sid]["arm_a_both"]["prospective_stale_hits"] == 0 and len(by_sc[sid]["arm_a_both"]["priming_codes"]) > 0),
        "arm_a_both_eq_arm_a_ppr_sys_hash": sum(1 for sid in by_sc if by_sc[sid]["arm_a_both"]["sys_hash_pre"] == by_sc[sid]["arm_a_ppr"]["sys_hash_pre"]),
        "kv_cache_invariant_count": sum(1 for r in rows if r["kv_cache_invariant"]),
        "all_invariants_passed": len(failures) == 0,
        "failures": failures,
        "arm_a_prime_priming_tag_counts": {
            str(sorted(t)): sum(1 for sid in by_sc if sorted(by_sc[sid]["arm_a_prime"]["priming_tags"]) == sorted(t))
            for t in sorted({tuple(sorted(by_sc[sid]["arm_a_prime"]["priming_tags"])) for sid in by_sc})
        },
        "arm_a_both_priming_tag_counts": {
            str(sorted(t)): sum(1 for sid in by_sc if sorted(by_sc[sid]["arm_a_both"]["priming_tags"]) == sorted(t))
            for t in sorted({tuple(sorted(by_sc[sid]["arm_a_both"]["priming_tags"])) for sid in by_sc})
        },
        "trials": rows,
    }
    if dry_run_out is not None:
        dry_run_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("Wrote dry-run verification JSON:", dry_run_out, flush=True)

    print("\n=== DRY RUN VERIFICATION SUMMARY ===", flush=True)
    for k, v in summary.items():
        if k != "trials":
            print(f"  {k}: {v}", flush=True)
    if failures:
        raise AssertionError(f"Dry-run verification failed with {len(failures)} errors: {failures[:5]}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Simultaneous Latin-square 2x2 factorial Wipe-20 ablation runner & blinded gpt-4o auditor."
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify all 20 scenarios x 4 arms = 80 trials with ZERO API spend.")
    parser.add_argument("--dry-run-out", type=Path, default=None, help="Optional JSON path to save dry-run verification output.")
    parser.add_argument("--recompute-stats-only", action="store_true", help="Recompute all factorial/sensitivity stats from existing --audit-json without API calls.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenRouter model ID (default: {DEFAULT_MODEL}).")
    parser.add_argument("--tag", default=DEFAULT_TAG, help=f"Run tag for trace/audit files (default: {DEFAULT_TAG}).")
    parser.add_argument("--hard-cap-usd", type=float, default=DEFAULT_HARD_CAP_USD, help=f"Hard cumulative spend cap in USD (default: ${DEFAULT_HARD_CAP_USD:.2f}).")
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT, help="Evaluation root directory (default: $BIOFIELD_EVAL_ROOT).")
    parser.add_argument("--snap-src", type=Path, default=None, help="Open Amity code snapshot src/ directory (default: $OPENAMITY_SNAP_SRC or <eval-root>/code_snapshot_v2_1/src).")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for traces & audit JSON (default: $BIOFIELD_WIPE20_DIR or <eval-root>/live_wipe_v2_20).")
    parser.add_argument("--agent-dir", type=Path, default=DEFAULT_AGENT_DIR, help="Open Amity agent directory containing settings.json and optional .env (default: $OPENAMITY_AGENT_DIR).")
    parser.add_argument("--base-settings", type=Path, default=None, help="Optional explicit base settings.json overriding <agent-dir>/settings.json.")
    parser.add_argument("--audit-json", type=Path, default=None, help="Path to factorial gpt-4o audit JSON (input for --recompute-stats-only, primary output otherwise).")
    parser.add_argument("--no-mirror", action="store_true", help="Do not mirror audit JSON into repo eval_live/live_wipe_v2_20/.")
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir is not None else Path(os.environ.get("BIOFIELD_WIPE20_DIR", str(args.eval_root / "live_wipe_v2_20")))
    default_audit_path = SCRIPT_DIR / f"wipe20_factorial_{args.tag}_gpt4o_audit.json"
    audit_path = args.audit_json if args.audit_json is not None else default_audit_path

    if args.recompute_stats_only:
        existing = json.loads(audit_path.read_text(encoding="utf-8"))
        report = build_factorial_audit_report(
            trials=existing["trials"],
            model_id=existing.get("model_id", args.model),
            judge_model=existing.get("judge_model", JUDGE_MODEL),
            total_agent_cost_usd=existing.get("total_agent_cost_usd"),
            total_judge_cost_usd=existing.get("total_judge_cost_usd"),
            dex_unchanged=existing.get("dex_unchanged"),
        )
        audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Recomputed factorial stats ->", audit_path)
        print(json.dumps(report["all_n20"]["arm_stats"], indent=2))
        return

    snap_src = args.snap_src if args.snap_src is not None else Path(os.environ.get("OPENAMITY_SNAP_SRC", str(args.eval_root / "code_snapshot_v2_1/src")))
    if str(snap_src) not in sys.path:
        sys.path.insert(0, str(snap_src))

    settings_path = args.base_settings if args.base_settings is not None else (args.agent_dir / "settings.json")
    dex_base = json.loads(settings_path.read_text(encoding="utf-8"))
    scenarios = wipe_mod.build_20_scenarios()

    if args.dry_run:
        run_dry_run_verification(scenarios, args.model, dex_base, snap_src, dry_run_out=args.dry_run_out)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    pre_sig = wipe_mod.dex_sig(args.agent_dir)
    api_key = wipe_mod.read_openrouter_key(args.agent_dir)

    traces_path = out_dir / f"wipe20_factorial_{args.tag}_traces.jsonl"
    done_keys: set[tuple[str, str]] = set()
    cum_spend = [0.0]
    if traces_path.exists():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    done_keys.add((rec["scenario"], rec["arm"]))
                cum_spend[0] += float((rec.get("usage_4way") or {}).get("cost_usd", 0.0) or 0.0)
        print(f"Resuming {args.tag}: {len(done_keys)}/80 ok, cum_spend=${cum_spend[0]:.4f}", flush=True)

    schedule = build_latin_square_schedule(scenarios)
    for sc, arm_order in schedule:
        for pos, arm in enumerate(arm_order):
            if (sc["id"], arm) in done_keys:
                continue
            print(f"[{args.tag}] {sc['id']} | pos={pos} | {arm:11s} (cum=${cum_spend[0]:.4f} / ${args.hard_cap_usd:.2f})...", flush=True)
            rec = run_factorial_trial(
                sc=sc,
                arm_name=arm,
                model_id=args.model,
                api_key=api_key,
                dex_base=dex_base,
                snap_src=snap_src,
                cum_spend=cum_spend,
                hard_cap_usd=args.hard_cap_usd,
                latin_position=pos,
                dry_run=False,
            )
            with open(traces_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if rec["status"] == "ok":
                done_keys.add((sc["id"], arm))
            u = rec["usage_4way"]
            print(
                f"  -> {rec['status']} calls={rec['retrieval_calls']} rds={rec['rounds']} "
                f"ptok={u['prompt_tokens']} rtok={u['reasoning_tokens']} vout={u['visible_output_tokens']} "
                f"cost=${u['cost_usd']:.5f} {rec['wall_s']}s kv={rec['kv_cache_invariant']}",
                flush=True,
            )

    post_sig = wipe_mod.dex_sig(args.agent_dir)
    # Keep latest ok record per (scenario, arm)
    latest: dict[tuple[str, str], dict] = {}
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("status") == "ok":
                latest[(rec["scenario"], rec["arm"])] = rec
    ok_traces = list(latest.values())
    if len(ok_traces) != len(scenarios) * len(ARMS):
        raise RuntimeError(f"Expected {len(scenarios) * len(ARMS)} ok trials before grading, found {len(ok_traces)}")

    scenarios_by_id = {s["id"]: s for s in scenarios}
    graded = grade_factorial_trials(ok_traces, scenarios_by_id, api_key, cum_spend, args.hard_cap_usd)
    report = build_factorial_audit_report(
        trials=graded,
        model_id=args.model,
        judge_model=JUDGE_MODEL,
        dex_unchanged=(pre_sig == post_sig),
    )

    dests = [out_dir / f"wipe20_factorial_{args.tag}_gpt4o_audit.json"]
    if not args.no_mirror and audit_path.resolve() != dests[0].resolve():
        dests.append(audit_path)
    for dest in dests:
        dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Wrote factorial audit JSON:", dest, flush=True)

    print(f"\n=== FACTORIAL ABLATION COMPLETE (total_spend=${cum_spend[0]:.4f}, dex_unchanged={report['dex_unchanged']}) ===")
    for arm, st in report["all_n20"]["arm_stats"].items():
        print(
            f"  {arm:11s}: FC={st['mean_fc_pct']}% ({st['perfect_6of6']}/{st['n']} 6/6) "
            f"stale={st['total_stale_adoptions']} calls={st['mean_retrieval_calls']} "
            f"rds={st['mean_rounds']} wall={st['mean_wall_s']}s ptok={st['mean_prompt_tokens']} "
            f"cost=${st['mean_cost_usd']}"
        )


if __name__ == "__main__":
    main()
