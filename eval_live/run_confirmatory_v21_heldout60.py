#!/usr/bin/env python3
"""
Predeclared Confirmatory Held-Out Benchmark Runner — Morphological Memory v2.1 (n=60, 180 trials).
Protocol: 2026-11-28_v2_1_confirmatory_protocol.md

Strict Guarantees:
- Draws 60 stratified items strictly from remaining_heldout_ids (363 untouched items =
  399 heldout_pool_ids minus 36 heldout_36 selected_question_ids; asserts ZERO overlap
  with both dev_pool_ids and heldout_36; leaves 303 untouched items locked in reserve).
- Deterministic seed=20261128: 10 items per question_type across all 6 LongMemEval categories,
  including 1 _abs abstention per eligible category (4 _abs + 56 regular = 60).
- Strips all gold labels into a 0400-locked heldout_60_sealed_key.json never read during execution.
- Runs 3 component-attributed arms on the EXACT SAME frozen code_snapshot_v2_1/src binary:
    * arm_b0: v0.3.9 baseline (dense only, naive 300-char preview, morpho OFF)
    * arm_b1: v2.1 retrieval-only (WP1 Equal RRF + WP2 450-char centered snippets, morpho OFF)
    * arm_a : v2.1 full morphological (B1 + WP4 semantic bridges/highway + WP5 v2.1 partial-hint priming max_chars=750)
- Per-item deterministic base ingest cloned into isolated /tmp arm sandboxes (with arm-specific
  sidecar removal for B0/B1 and semantic-bridge consolidation for A) for 3x faster embedding with
  100% mathematical isolation.
- Randomized arm execution order per item; live Dex SHA-256 verified unchanged; hard $12.00 USD cap.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import sys
import threading
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
SNAP_SRC = EVAL_ROOT / "code_snapshot_v2_1/src"
DATASET_PATH = EVAL_ROOT / "datasets/longmemeval_s_cleaned.json"
SPLIT_MANIFEST_PATH = EVAL_ROOT / "pilot_v039/dataset_split_manifest.json"
HELDOUT36_MANIFEST_PATH = EVAL_ROOT / "heldout_v2/heldout_36_manifest.json"
OUT_DIR = EVAL_ROOT / "heldout_v2_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROD_DATA = Path.home() / ".var/app/com.openamity.OpenAmity/data"
DEX_PROD_DIR = PROD_DATA / "agents/fff58493-a52b-4fa4-afbc-151164308b05"

HARD_CAP_USD = 12.00
HELDOUT_SEED = 20261128
TARGET_N = 60

sys.path.insert(0, str(SNAP_SRC))


class HardCapExceeded(RuntimeError):
    pass


def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(OUT_DIR / "heldout60_run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def evict_chroma_clients():
    try:
        from mempalace.backends import chroma as _mp_chroma
        _mp_chroma._drain_live_backends()
        _mp_chroma._clear_chroma_system_cache()
    except Exception:
        pass
    gc.collect()


def dex_authoritative_state_signature() -> dict:
    sig = {}
    for rel in [
        "settings.json",
        "trajectory.json",
        "mempalace/chroma.sqlite3",
        "mempalace/mirrors.json",
        "mempalace/short_term_mem.json",
    ]:
        p = DEX_PROD_DIR / rel
        if p.exists():
            sig[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    mg = DEX_PROD_DIR / "mempalace/morpho_graph.db"
    if mg.exists():
        conn = sqlite3.connect(f"file:{mg}?mode=ro", uri=True, timeout=5.0)
        try:
            nodes = conn.execute("SELECT COUNT(*) FROM morpho_nodes").fetchone()[0]
            edges = conn.execute("SELECT COUNT(*) FROM morpho_edges").fetchone()[0]
            setpoints = conn.execute("SELECT COUNT(*) FROM morpho_setpoints").fetchone()[0]
            sig["morpho_counts"] = {"nodes": nodes, "edges": edges, "setpoints": setpoints}
        finally:
            conn.close()
    return sig


def read_openrouter_key_from_prod() -> str:
    env_path = DEX_PROD_DIR / ".env"
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("OPENROUTER_API_KEY="):
            val = s.split("=", 1)[1].strip().strip('"').strip("'")
            if val:
                return val
    raise RuntimeError("OPENROUTER_API_KEY missing")


def snapshot_core_hashes() -> dict:
    hashes = {}
    for rel in [
        "core/palace_fts.py",
        "core/mempalace_manager.py",
        "core/morphological_layer.py",
        "core/orchestrator.py",
        "core/openrouter_worker.py",
        "config/settings.default.json",
    ]:
        p = SNAP_SRC / rel
        if p.exists():
            hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def prepare_heldout_60_slice():
    scrubbed_path = OUT_DIR / "heldout_60_scrubbed_inputs.json"
    sealed_path = OUT_DIR / "heldout_60_sealed_key.json"
    manifest_out = OUT_DIR / "heldout_60_manifest.json"

    if scrubbed_path.exists() and sealed_path.exists() and manifest_out.exists():
        log("Loaded existing deterministic heldout_60_scrubbed_inputs.json")
        return json.loads(scrubbed_path.read_text(encoding="utf-8"))

    split_manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    h36_manifest = json.loads(HELDOUT36_MANIFEST_PATH.read_text(encoding="utf-8"))
    dev_ids = set(split_manifest["dev_pool_ids"])
    h36_ids = set(h36_manifest["selected_question_ids"])
    all_heldout_ids = set(split_manifest["heldout_pool_ids"])
    remaining_ids = all_heldout_ids - h36_ids

    assert not (dev_ids & all_heldout_ids), "CRITICAL: overlap between dev and heldout pools!"
    assert len(remaining_ids) == 363, f"Expected 363 remaining heldout items, got {len(remaining_ids)}"

    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    by_qid = {str(x["question_id"]): x for x in data}

    rng = random.Random(HELDOUT_SEED)
    by_type = defaultdict(lambda: {"regular": [], "abs": []})
    for qid in sorted(remaining_ids):
        item = by_qid[qid]
        qtype = str(item["question_type"])
        bucket = "abs" if qid.endswith("_abs") else "regular"
        by_type[qtype][bucket].append(item)

    target_types = [
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "temporal-reasoning",
        "knowledge-update",
        "multi-session",
    ]
    selected_raw = []
    # Stratified 10 per type; include 1 _abs per type that has _abs items (4 _abs + 56 regular = 60)
    for t in target_types:
        reg = sorted(by_type[t]["regular"], key=lambda x: str(x["question_id"]))
        ab = sorted(by_type[t]["abs"], key=lambda x: str(x["question_id"]))
        rng.shuffle(reg)
        rng.shuffle(ab)
        if ab:
            selected_raw.append(ab[0])
            selected_raw.extend(reg[:9])
        else:
            selected_raw.extend(reg[:10])

    assert len(selected_raw) == TARGET_N, f"Expected {TARGET_N}, got {len(selected_raw)}"
    rng.shuffle(selected_raw)

    scrubbed_items = []
    sealed_items = []
    selected_qids = []

    for idx, raw in enumerate(selected_raw, start=1):
        raw_qid = str(raw["question_id"])
        assert raw_qid in remaining_ids, f"LEAK GUARD TRIPPED (not in remaining): {raw_qid}"
        assert raw_qid not in dev_ids, f"LEAK GUARD TRIPPED (in dev): {raw_qid}"
        assert raw_qid not in h36_ids, f"LEAK GUARD TRIPPED (in h36): {raw_qid}"
        selected_qids.append(raw_qid)

        eval_id = f"k_{idx:02d}"
        ans_sess_set = set(raw.get("answer_session_ids") or [])
        raw_sess_ids = raw.get("haystack_session_ids") or []
        raw_dates = raw.get("haystack_dates") or []
        raw_sessions = raw.get("haystack_sessions") or []

        ans_indices = [
            i for i, sid in enumerate(raw_sess_ids)
            if sid in ans_sess_set or str(sid).startswith("answer_")
        ]

        clean_sessions = []
        gold_session_excerpts = []
        for s_idx, sess_turns in enumerate(raw_sessions):
            s_date = str(raw_dates[s_idx]) if s_idx < len(raw_dates) else "Unknown Date"
            clean_turns = [
                {"role": str(t.get("role", "user")), "content": str(t.get("content", ""))}
                for t in sess_turns
            ]
            clean_sessions.append({"session_num": s_idx + 1, "date": s_date, "turns": clean_turns})
            if s_idx in ans_indices:
                excerpt_lines = [f"{t['role']}: {t['content']}" for t in clean_turns]
                gold_session_excerpts.append({
                    "session_num": s_idx + 1,
                    "date": s_date,
                    "text": "\n".join(excerpt_lines)[:6000],
                })

        scrubbed_entry = {
            "eval_item_id": eval_id,
            "question_date": str(raw["question_date"]),
            "question": str(raw["question"]),
            "sessions": clean_sessions,
        }
        chk = json.dumps({"id": eval_id, "qdate": scrubbed_entry["question_date"]})
        assert "_abs" not in chk and "answer_" not in chk
        scrubbed_items.append(scrubbed_entry)

        sealed_items.append({
            "eval_item_id": eval_id,
            "raw_question_id": raw_qid,
            "question_type": str(raw["question_type"]),
            "is_abstention": raw_qid.endswith("_abs"),
            "question_date": str(raw["question_date"]),
            "question": str(raw["question"]),
            "answer": raw.get("answer"),
            "answer_session_ids": raw.get("answer_session_ids"),
            "answer_session_indices_1based": [i + 1 for i in ans_indices],
            "gold_session_excerpts": gold_session_excerpts,
        })

    type_counts = defaultdict(int)
    abs_count = 0
    for s in sealed_items:
        type_counts[s["question_type"]] += 1
        if s["is_abstention"]:
            abs_count += 1

    meta = {
        "seed": HELDOUT_SEED,
        "selected_count": len(selected_qids),
        "abstention_count": abs_count,
        "type_counts": dict(sorted(type_counts.items())),
        "dev_overlap_count": len(set(selected_qids) & dev_ids),
        "heldout36_overlap_count": len(set(selected_qids) & h36_ids),
        "remaining_untouched_heldout_count": len(remaining_ids - set(selected_qids)),
        "selected_question_ids": selected_qids,
        "snapshot_v2_1_sha256": snapshot_core_hashes(),
    }
    assert meta["dev_overlap_count"] == 0
    assert meta["heldout36_overlap_count"] == 0
    assert meta["remaining_untouched_heldout_count"] == 303
    manifest_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sealed_path.write_text(json.dumps(sealed_items, indent=2), encoding="utf-8")
    os.chmod(sealed_path, 0o400)
    scrubbed_path.write_text(json.dumps(scrubbed_items, indent=2), encoding="utf-8")

    log(
        f"Prepared {len(scrubbed_items)}-item scrubbed held-out slice "
        f"(abs={abs_count}, dev_overlap=0, h36_overlap=0, reserve=303, types={dict(type_counts)})."
    )
    del data
    gc.collect()
    return scrubbed_items


class HeadlessEvalOrchestrator:
    def __init__(self, agent_id: str):
        from core.settings_manager import SettingsManager
        from core.config_manager import ConfigManager
        from core.mempalace_manager import MemPalaceManager
        from core.cerebrum import Cerebrum

        self.agent_id = agent_id
        self.settings_manager = SettingsManager(agent_id=agent_id)
        self.config_manager = ConfigManager()
        self.mempalace_manager = MemPalaceManager(agent_id=agent_id)
        self.session_fatigue_tokens = 0
        self.current_task_weight = 0
        self._is_sleep_cycle = False
        self.active_subagents = {}
        self.gemini_worker = None
        self.cerebrum = Cerebrum(
            orchestrator=self,
            settings_manager=self.settings_manager,
            skills_dir=str(SNAP_SRC / "tools"),
            manual_path=str(SNAP_SRC / "memory/agent_manual.md"),
        )

    @property
    def agent_uid(self) -> str:
        return self.settings_manager.get("core.agent.uid", "+OA-EVAL-0021")

    def get_fatigue(self) -> float:
        return float(self.session_fatigue_tokens) / 400000.0

    def build_system_prompt(self, tools=None):
        from core.prompt_context import fit_system_prompt, format_prompt_footprint
        parts = []
        l0 = self.mempalace_manager.get_l0_identity()
        if l0:
            parts.append(l0)
        dynamic_memory = self.mempalace_manager.wake_up_dynamic()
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

    def deliver_memory_refresh(self, context):
        from core.prompt_context import replace_memory_context, fit_system_prompt
        self.build_system_prompt()
        decls = self.cerebrum.get_all_tool_declarations()
        prompt = fit_system_prompt(replace_memory_context(self.system_prompt, context), self.settings_manager, decls)
        if self.gemini_worker is not None:
            self.gemini_worker.update_system_instruction(prompt)
        self.system_prompt = prompt


def build_arm_settings(arm_name: str, dex_base_settings: dict) -> dict:
    s = copy.deepcopy(dex_base_settings)
    s["core"]["paused"] = False
    s["core"]["mute"] = True
    s["core"]["first-run"] = False
    s["core"]["api-provider"] = "openrouter"
    s["core"]["openrouter"]["model"] = "google/gemini-4-hydrogen"
    s["core"]["openrouter"]["thinking-level"] = "low"

    if arm_name == "arm_b0":
        s["core"]["mempalace"] = {
            "hybrid_search": False,
            "rrf_k": 60.0,
            "snippet_query_centered": False,
            "snippet_max_chars": 300,
        }
        s["core"]["morphological_memory"] = {
            "enabled": False, "top_k": 5, "eta": 1.0, "decay_per_minute": 0.002,
            "max_coactivation_set": 16, "gamma": 0.6, "leak": 0.8, "dissipation": 0.05,
            "dt": 0.1, "n_steps": 25, "prospective_min_potential": 0.25,
            "perturbation_priming": False, "search_associative_hint": False,
        }
    elif arm_name == "arm_b1":
        s["core"]["mempalace"] = {
            "hybrid_search": True,
            "rrf_k": 60.0,
            "snippet_query_centered": True,
            "snippet_max_chars": 450,
        }
        s["core"]["morphological_memory"] = {
            "enabled": False, "top_k": 5, "eta": 1.0, "decay_per_minute": 0.002,
            "max_coactivation_set": 16, "gamma": 0.6, "leak": 0.8, "dissipation": 0.05,
            "dt": 0.1, "n_steps": 25, "prospective_min_potential": 0.25,
            "perturbation_priming": False, "search_associative_hint": False,
        }
    elif arm_name in ("arm_a", "base_ingest"):
        s["core"]["mempalace"] = {
            "hybrid_search": True,
            "rrf_k": 60.0,
            "snippet_query_centered": True,
            "snippet_max_chars": 450,
        }
        s["core"]["morphological_memory"] = {
            "enabled": True, "top_k": 5, "eta": 1.0, "decay_per_minute": 0.002,
            "max_coactivation_set": 16, "gamma": 0.6, "leak": 0.8, "dissipation": 0.05,
            "dt": 0.1, "n_steps": 25, "prospective_min_potential": 0.25,
            "perturbation_priming": True,
            "priming_sim_strong": 0.45,
            "priming_sim_corroborated": 0.35,
            "priming_morpho_min_potential": 0.32,
            "priming_max_chars": 750,
            "search_associative_hint": True,
            "search_associative_min_potential": 0.35,
        }
    else:
        raise ValueError(f"Unknown arm: {arm_name}")

    s["core"]["tools"] = {
        "mempalace": True, "trajectory": True, "system": True, "datetime": True,
        "contacts": False, "chatroom": False, "email": False, "email_archive_local": False,
        "pulsetool": False, "speaker": False, "terminal": False, "whatsapp": False,
        "moltbook": False, "mastodon": False, "subagent": False, "websearch": False,
        "media": False, "browser": False, "email_delete_from_server": False,
    }
    return s


def write_causal_recent_trajectory(agent_dir: Path, sessions: list):
    short_term = []
    recent = sessions[-3:] if len(sessions) >= 3 else sessions
    for idx, sess in enumerate(reversed(recent), start=1):
        user_msg = ""
        for t in sess["turns"]:
            if t["role"] == "user" and len(t["content"].strip()) >= 15:
                user_msg = t["content"].strip().replace("\n", " ")[:240]
                break
        if user_msg:
            short_term.append({
                "id": f"asp_hist_{idx:02d}",
                "description": f"Ongoing user context ({sess['date']}): {user_msg}",
                "why": "Maintain continuity with recent user conversation threads",
                "sphere_level": 2, "status": "active", "created_at": "2026-01-01T00:00:00",
            })
    if not short_term:
        short_term.append({
            "id": "asp_hist_01",
            "description": "Support user accurately using past conversation records.",
            "why": "Continuity", "sphere_level": 2, "status": "active", "created_at": "2026-01-01T00:00:00",
        })
    traj = {
        "aspirations": {"short_term": short_term, "medium_term": [], "long_term": []},
        "tasks": [], "archived_aspirations": [], "archived_tasks": [],
    }
    (agent_dir / "trajectory.json").write_text(json.dumps(traj, indent=2), encoding="utf-8")


def build_base_palace(base_dir: Path, eval_id: str, sessions: list, api_key: str, dex_base_settings: dict) -> tuple[Path, dict]:
    if base_dir.exists():
        shutil.rmtree(base_dir)
    xdg_data = base_dir / "data"
    agent_id = f"base-{eval_id}"
    agent_dir = xdg_data / "agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    (xdg_data / "config.json").write_text(json.dumps({
        "agents": [{"id": agent_id, "name": "DexEvalV21", "active": True}],
        "active_agent": agent_id,
    }, indent=2), encoding="utf-8")
    (agent_dir / "settings.json").write_text(json.dumps(build_arm_settings("base_ingest", dex_base_settings), indent=2), encoding="utf-8")
    env_file = agent_dir / ".env"
    env_file.write_text(f"OPENROUTER_API_KEY={api_key}\n", encoding="utf-8")
    os.chmod(env_file, 0o600)

    os.environ["XDG_DATA_HOME"] = str(xdg_data)
    os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")

    orch = HeadlessEvalOrchestrator(agent_id)
    mm = orch.mempalace_manager
    t0 = time.monotonic()
    drawer_count = 0
    for sess in sessions:
        s_num, s_date, turns = sess["session_num"], sess["date"], sess["turns"]
        blocks, cur_lines, cur_chars = [], [], 0
        for t in turns:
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
            mm.add_memory(content=header + body, wing="default", room="events", source_file=f"session_{s_num:03d}")
            drawer_count += 1
        mm.flush_turn_coactivation(is_sleep_cycle=False)

    meta = {
        "ingested_sessions": len(sessions),
        "ingested_drawers": drawer_count,
        "base_ingest_elapsed_s": round(time.monotonic() - t0, 3),
        "fts_count": mm.fts_index.count() if getattr(mm, "fts_index", None) else 0,
    }
    del orch
    evict_chroma_clients()
    return agent_dir / "mempalace", meta


def run_single_trial(item: dict, arm_name: str, base_mempalace: Path, base_meta: dict, api_key: str, dex_base_settings: dict, cumulative_spend: list) -> dict:
    eval_id = item["eval_item_id"]
    arm_dir = Path(f"/tmp/oa_v21_h60_{eval_id}_{arm_name}")
    if arm_dir.exists():
        shutil.rmtree(arm_dir)

    xdg_data = arm_dir / "data"
    agent_id = f"v21-{eval_id}-{arm_name}"
    agent_dir = xdg_data / "agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    (xdg_data / "config.json").write_text(json.dumps({
        "agents": [{"id": agent_id, "name": "DexEvalV21", "active": True}],
        "active_agent": agent_id,
    }, indent=2), encoding="utf-8")
    (agent_dir / "settings.json").write_text(json.dumps(build_arm_settings(arm_name, dex_base_settings), indent=2), encoding="utf-8")
    env_file = agent_dir / ".env"
    env_file.write_text(f"OPENROUTER_API_KEY={api_key}\n", encoding="utf-8")
    os.chmod(env_file, 0o600)

    # Clone deterministic base mempalace and strip arm-excluded sidecars for strict isolation
    arm_mp = agent_dir / "mempalace"
    shutil.copytree(base_mempalace, arm_mp)
    if arm_name == "arm_b0":
        for pat in ("palace_fts.db*", "morpho_graph.db*"):
            for f in arm_mp.glob(pat):
                f.unlink(missing_ok=True)
    elif arm_name == "arm_b1":
        for f in arm_mp.glob("morpho_graph.db*"):
            f.unlink(missing_ok=True)

    os.environ["XDG_DATA_HOME"] = str(xdg_data)
    os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")

    orch = None
    worker = None
    try:
        bridge_meta = None
        graph_status = None
        if arm_name == "arm_a":
            orch_pre = HeadlessEvalOrchestrator(agent_id)
            if hasattr(orch_pre.mempalace_manager, "consolidate_semantic_bridges"):
                bridge_meta = orch_pre.mempalace_manager.consolidate_semantic_bridges(sem_threshold=0.60, top_k=2)
            graph_status = orch_pre.mempalace_manager.get_graph_status()
            del orch_pre
            evict_chroma_clients()

        write_causal_recent_trajectory(agent_dir, item["sessions"])

        # Fresh wake-up session (hard context break)
        orch = HeadlessEvalOrchestrator(agent_id)
        col_chk = orch.mempalace_manager._get_collection(create=False)
        if col_chk is None or col_chk.count() < base_meta["ingested_drawers"]:
            raise RuntimeError(f"Palace verification failed after clone: count={col_chk.count() if col_chk else None}")
        all_decls = orch.cerebrum.get_all_tool_declarations()
        allowed_decls = [
            d for d in all_decls
            if d["name"].startswith(("MemPalace_", "Trajectory_"))
            or d["name"] in ("System_read_manual", "System_contemplate")
        ]
        sys_prompt, dyn_mem, _ = orch.build_system_prompt(tools=allowed_decls)
        sys_hash_pre = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()

        prospective_injected = "Prospective Attractors" in dyn_mem
        prospective_drawer_ids = re.findall(r"\[Drawer #(drawer_[a-zA-Z0-9_]+)\]", dyn_mem) if prospective_injected else []

        priming_hint = ""
        priming_drawer_ids = []
        priming_has_highway = False
        if arm_name == "arm_a" and hasattr(orch.mempalace_manager, "prime_for_input"):
            priming_hint = orch.mempalace_manager.prime_for_input(item["question"]) or ""
            if priming_hint:
                priming_drawer_ids = re.findall(r"\[Drawer #(drawer_[a-zA-Z0-9_]+)\]", priming_hint)
                priming_has_highway = ("highway V=" in priming_hint)

        sys_hash_post = hashlib.sha256(orch.system_prompt.encode("utf-8")).hexdigest()
        kv_cache_invariant = (sys_hash_pre == sys_hash_post)

        from core.openrouter_worker import OpenRouterWorker
        from core.session_cache import has_fake_tool_invocation_text

        worker = OpenRouterWorker(agent_id=agent_id)
        orch.gemini_worker = worker
        if not worker.available:
            raise RuntimeError(f"OpenRouterWorker unavailable: {worker.last_error}")

        orig_create = worker.client.chat.completions.create
        api_calls_telemetry = []

        def traced_create(*args, **kwargs):
            if cumulative_spend[0] >= HARD_CAP_USD:
                raise HardCapExceeded(f"Cumulative spend ${cumulative_spend[0]:.4f} hit hard cap ${HARD_CAP_USD:.2f}")
            t0 = time.monotonic()
            stream = orig_create(*args, **kwargs)
            call_rec = {"gen_id": None, "chunk_usage": None}
            api_calls_telemetry.append(call_rec)

            def gen_wrapper():
                for chunk in stream:
                    if getattr(chunk, "id", None) and not call_rec["gen_id"]:
                        call_rec["gen_id"] = chunk.id
                    if getattr(chunk, "usage", None):
                        u = chunk.usage
                        ud = u.model_dump() if hasattr(u, "model_dump") else {}
                        if isinstance(ud, dict) and (ud.get("total_tokens", 0) or 0) > 0:
                            prev_cost = (call_rec["chunk_usage"] or {}).get("cost", 0.0) if isinstance(call_rec["chunk_usage"], dict) else 0.0
                            call_rec["chunk_usage"] = ud
                            c = ud.get("cost")
                            if isinstance(c, (int, float)):
                                cumulative_spend[0] += max(0.0, float(c) - float(prev_cost or 0.0))
                    yield chunk
                call_rec["elapsed_s"] = round(time.monotonic() - t0, 3)

            return gen_wrapper()

        worker.client.chat.completions.create = traced_create

        done_event = threading.Event()
        state = {"final_text": "", "error": None, "tool_trace": [], "rounds": 0, "fake_nudged": False}

        def on_thought(text, function_calls):
            state["rounds"] += 1
            clean_assistant = (getattr(worker, "last_assistant_text", "") or "").strip()
            clean = clean_assistant if clean_assistant else (text or "").strip()
            if not function_calls:
                if has_fake_tool_invocation_text(clean) and not state["fake_nudged"] and state["rounds"] < 8:
                    state["fake_nudged"] = True
                    def _nudge():
                        time.sleep(0.02)
                        worker.send_prompt(
                            "[System Error: ZERO native tool calls were received because you wrote tool syntax as plain text. "
                            "Re-invoke your intended tool(s) now via native function calling, or provide your final answer.]"
                        )
                    threading.Thread(target=_nudge, daemon=True).start()
                    return
                state["final_text"] = clean
                done_event.set()
                return

            if state["rounds"] >= 8:
                state["final_text"] = f"[MAX_ROUNDS_REACHED] {clean}"
                done_event.set()
                return

            def _run_tools_async(calls_snapshot):
                time.sleep(0.02)
                responses = []
                for call in calls_snapshot:
                    state["tool_trace"].append({"round": state["rounds"], "name": call.name, "args": call.args})
                    res_str = orch.cerebrum.execute_tool_call(call.name, call.args or {}, call_id=getattr(call, "id", None))
                    responses.append((call.name, {"result": str(res_str)}))
                orch.mempalace_manager.flush_turn_coactivation(is_sleep_cycle=False)
                worker.send_function_responses(responses)

            threading.Thread(target=_run_tools_async, args=(list(function_calls),), daemon=True).start()

        def on_error(err):
            state["error"] = str(err)
            done_event.set()

        worker.thought_received.connect(on_thought)
        worker.error_occurred.connect(on_error)
        worker.start_session(sys_prompt, tools=allowed_decls)

        prompt_parts = [
            "[CHANNEL: HEADLESS_EVAL_TEXT]\n"
            "Note: Speaker tools are disabled in this headless text session. Search or inspect your MemPalace memory drawers as needed to verify facts and dates before answering; if the user's history does not contain the answer or the premise is unsubstantiated in memory, state clearly that the information is not in your records rather than guessing. Once ready, output your concise final answer directly as plain text with zero tool calls."
        ]
        if priming_hint:
            prompt_parts.append(priming_hint.strip())
        prompt_parts.append(f"[Current Date/Time: {item['question_date']}]\n[User]: {item['question']}")
        q_prompt = "\n\n".join(prompt_parts)

        t_q0 = time.monotonic()
        worker.send_prompt(q_prompt)
        finished = done_event.wait(timeout=120.0)
        query_wall_s = round(time.monotonic() - t_q0, 3)
        if not finished:
            state["error"] = "TIMEOUT_120S"
            if hasattr(worker, "abort"):
                worker.abort()
        worker.stop_session()

        prompt_toks = comp_toks = reas_toks = cached_toks = unreported_calls = 0
        trial_cost = 0.0
        for rec in api_calls_telemetry:
            cu = rec.get("chunk_usage") if isinstance(rec.get("chunk_usage"), dict) else {}
            if (cu.get("total_tokens", 0) or 0) > 0:
                prompt_toks += int(cu.get("prompt_tokens", 0) or 0)
                comp_toks += int(cu.get("completion_tokens", 0) or 0)
                ctd = cu.get("completion_tokens_details") or {}
                ptd = cu.get("prompt_tokens_details") or {}
                reas_toks += int(ctd.get("reasoning_tokens", 0) or 0)
                cached_toks += int(ptd.get("cached_tokens", 0) or 0)
                if isinstance(cu.get("cost"), (int, float)):
                    trial_cost += float(cu["cost"])
                else:
                    unreported_calls += 1
            else:
                unreported_calls += 1

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "eval_item_id": eval_id,
            "arm": arm_name,
            "status": "ok" if (finished and not state["error"]) else "operational_error",
            "error": state["error"],
            "ingest_meta": {**base_meta, "bridge_meta": bridge_meta, "graph_status": graph_status},
            "system_prompt_chars": len(sys_prompt),
            "kv_cache_invariant": kv_cache_invariant,
            "prospective_injected": prospective_injected,
            "prospective_drawer_ids": prospective_drawer_ids,
            "priming_fired": bool(priming_hint),
            "priming_has_highway": priming_has_highway,
            "priming_chars": len(priming_hint),
            "priming_drawer_ids": priming_drawer_ids,
            "priming_full": priming_hint,
            "rounds": state["rounds"],
            "tool_call_count": len(state["tool_trace"]),
            "tool_trace": state["tool_trace"],
            "query_wall_s": query_wall_s,
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "reasoning_tokens": reas_toks,
                "cached_tokens": cached_toks,
                "cost_usd": round(trial_cost, 6),
                "unreported_api_calls": unreported_calls,
            },
            "final_answer": state["final_text"],
        }
    finally:
        try:
            if worker is not None:
                worker.stop_session()
        except Exception:
            pass
        del worker, orch
        evict_chroma_clients()
        shutil.rmtree(arm_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    scrubbed_items = prepare_heldout_60_slice()
    if args.prepare_only:
        print("Prepare-only complete. Manifest written.")
        return

    dex_pre = dex_authoritative_state_signature()
    api_key = read_openrouter_key_from_prod()
    dex_base_settings = json.loads((DEX_PROD_DIR / "settings.json").read_text(encoding="utf-8"))

    traces_path = OUT_DIR / "heldout_60_raw_traces.jsonl"
    completed_keys = set()
    cumulative_spend = [0.0]

    if traces_path.exists():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed_keys.add((rec["eval_item_id"], rec["arm"]))
                cumulative_spend[0] += float((rec.get("usage") or {}).get("cost_usd", 0.0) or 0.0)
        log(f"Resuming: {len(completed_keys)}/{TARGET_N*3} trials recorded; cumulative spend=${cumulative_spend[0]:.4f}")

    t_all0 = time.monotonic()
    for idx, item in enumerate(scrubbed_items, start=1):
        eval_id = item["eval_item_id"]
        arm_rng = random.Random(f"{HELDOUT_SEED}_{eval_id}")
        arms = ["arm_b0", "arm_b1", "arm_a"]
        arm_rng.shuffle(arms)
        pending_arms = [a for a in arms if (eval_id, a) not in completed_keys]
        if not pending_arms:
            continue

        base_dir = Path(f"/tmp/oa_v21_base_{eval_id}")
        try:
            base_mp, base_meta = build_base_palace(base_dir, eval_id, item["sessions"], api_key, dex_base_settings)
            log(f"Base palace [{idx:2d}/{TARGET_N}] {eval_id}: {base_meta['ingested_drawers']} drawers in {base_meta['base_ingest_elapsed_s']}s")

            for arm in pending_arms:
                log(f"Starting [{idx:2d}/{TARGET_N}] {eval_id} | {arm} (spend=${cumulative_spend[0]:.4f})...")
                try:
                    rec = run_single_trial(item, arm, base_mp, base_meta, api_key, dex_base_settings, cumulative_spend)
                except HardCapExceeded as cap_err:
                    log(f"ABORTING RUN: {cap_err}")
                    raise
                except Exception as e:
                    rec = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "eval_item_id": eval_id,
                        "arm": arm,
                        "status": "operational_error",
                        "error": f"{type(e).__name__}: {e}",
                        "traceback": traceback.format_exc(),
                        "usage": {"cost_usd": 0.0},
                        "final_answer": "",
                    }
                with open(traces_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                completed_keys.add((eval_id, arm))
                u = rec.get("usage") or {}
                log(
                    f"Done {eval_id} | {arm} -> {rec['status']} rounds={rec.get('rounds')} "
                    f"tools={rec.get('tool_call_count')} prime={rec.get('priming_fired')} hw={rec.get('priming_has_highway')} "
                    f"cost=${u.get('cost_usd', 0.0):.4f} cum=${cumulative_spend[0]:.4f} wall={rec.get('query_wall_s')}s"
                )
        finally:
            shutil.rmtree(base_dir, ignore_errors=True)

    dex_post = dex_authoritative_state_signature()
    summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "total_trials": len(completed_keys),
        "cumulative_spend_usd": round(cumulative_spend[0], 6),
        "wall_clock_s": round(time.monotonic() - t_all0, 2),
        "dex_authoritative_state_unchanged": (dex_pre == dex_post),
        "dex_pre": dex_pre,
        "dex_post": dex_post,
    }
    (OUT_DIR / "heldout_60_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("HELDOUT_60 COMPLETE: " + json.dumps({
        "total_trials": summary["total_trials"],
        "cumulative_spend_usd": summary["cumulative_spend_usd"],
        "wall_clock_s": summary["wall_clock_s"],
        "dex_authoritative_state_unchanged": summary["dex_authoritative_state_unchanged"],
    }))


if __name__ == "__main__":
    main()
