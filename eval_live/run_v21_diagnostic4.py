#!/usr/bin/env python3
"""
In-sample 4-item diagnostic sanity check for Morphological Memory v2.1 WP5 epistemic framing.
Items: h_21 (knowledge-update), h_29 (multi-session), h_23 (single-session-assistant), h_02 (single-session-preference).
STRICTLY DIAGNOSTIC (NEVER pooled into confirmatory held-out statistics).
"""
import copy
import gc
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from openai import OpenAI

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
SNAP_SRC = EVAL_ROOT / "code_snapshot_v2_1/src"
HELDOUT36_DIR = EVAL_ROOT / "heldout_v2"
OUT_DIR = EVAL_ROOT / "diagnostic_v2_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROD_DATA = Path.home() / ".var/app/com.openamity.OpenAmity/data"
DEX_PROD_DIR = PROD_DATA / "agents/fff58493-a52b-4fa4-afbc-151164308b05"

TARGET_IDS = ["h_21", "h_29", "h_23", "h_02"]
HARD_CAP_USD = 1.00

sys.path.insert(0, str(SNAP_SRC))


def read_openrouter_key() -> str:
    for line in (DEX_PROD_DIR / ".env").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("OPENROUTER_API_KEY="):
            return s.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENROUTER_API_KEY missing")


def dex_sig() -> dict:
    sig = {}
    for rel in ["settings.json", "trajectory.json", "mempalace/chroma.sqlite3", "mempalace/mirrors.json", "mempalace/short_term_mem.json"]:
        p = DEX_PROD_DIR / rel
        if p.exists():
            sig[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    mg = DEX_PROD_DIR / "mempalace/morpho_graph.db"
    if mg.exists():
        conn = sqlite3.connect(f"file:{mg}?mode=ro", uri=True, timeout=5.0)
        try:
            sig["morpho_counts"] = {
                "nodes": conn.execute("SELECT COUNT(*) FROM morpho_nodes").fetchone()[0],
                "edges": conn.execute("SELECT COUNT(*) FROM morpho_edges").fetchone()[0],
                "setpoints": conn.execute("SELECT COUNT(*) FROM morpho_setpoints").fetchone()[0],
            }
        finally:
            conn.close()
    return sig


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


def prepare_sandbox(arm_dir: Path, eval_id: str, api_key: str, dex_base_settings: dict) -> str:
    if arm_dir.exists():
        shutil.rmtree(arm_dir)
    xdg_data = arm_dir / "data"
    agent_id = f"v21diag-{eval_id}-arm_a"
    agent_dir = xdg_data / "agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    (xdg_data / "config.json").write_text(json.dumps({
        "agents": [{"id": agent_id, "name": "DexEvalV21", "active": True}],
        "active_agent": agent_id,
    }, indent=2), encoding="utf-8")

    s = copy.deepcopy(dex_base_settings)
    s["core"]["paused"] = False
    s["core"]["mute"] = True
    s["core"]["first-run"] = False
    s["core"]["api-provider"] = "openrouter"
    s["core"]["openrouter"]["model"] = "google/gemini-4-hydrogen"
    s["core"]["openrouter"]["thinking-level"] = "low"
    s["core"]["mempalace"] = {
        "hybrid_search": True,
        "rrf_k": 60.0,
        "snippet_query_centered": True,
        "snippet_max_chars": 450,
    }
    s["core"]["morphological_memory"] = {
        "enabled": True,
        "top_k": 5,
        "eta": 1.0,
        "decay_per_minute": 0.002,
        "max_coactivation_set": 16,
        "gamma": 0.6,
        "leak": 0.8,
        "dissipation": 0.05,
        "dt": 0.1,
        "n_steps": 25,
        "prospective_min_potential": 0.25,
        "perturbation_priming": True,
        "priming_sim_strong": 0.45,
        "priming_sim_corroborated": 0.35,
        "priming_morpho_min_potential": 0.32,
        "priming_max_chars": 750,
        "search_associative_hint": True,
        "search_associative_min_potential": 0.35,
    }
    s["core"]["tools"] = {
        "mempalace": True, "trajectory": True, "system": True, "datetime": True,
        "contacts": False, "chatroom": False, "email": False, "email_archive_local": False,
        "pulsetool": False, "speaker": False, "terminal": False, "whatsapp": False,
        "moltbook": False, "mastodon": False, "subagent": False, "websearch": False,
        "media": False, "browser": False, "email_delete_from_server": False,
    }
    (agent_dir / "settings.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    env_file = agent_dir / ".env"
    env_file.write_text(f"OPENROUTER_API_KEY={api_key}\n", encoding="utf-8")
    os.chmod(env_file, 0o600)
    return agent_id


def ingest(orch, sessions):
    mm = orch.mempalace_manager
    for sess in sessions:
        s_num, s_date, turns = sess["session_num"], sess["date"], sess["turns"]
        blocks, cur_lines, cur_chars = [], [], 0
        for t in turns:
            line = f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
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
        mm.flush_turn_coactivation(is_sleep_cycle=False)
    if hasattr(mm, "consolidate_semantic_bridges"):
        mm.consolidate_semantic_bridges(sem_threshold=0.60, top_k=2)


def write_traj(agent_dir: Path, sessions: list):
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
    traj = {"aspirations": {"short_term": short_term, "medium_term": [], "long_term": []}, "tasks": [], "archived_aspirations": [], "archived_tasks": []}
    (agent_dir / "trajectory.json").write_text(json.dumps(traj, indent=2), encoding="utf-8")


def run_item(item, api_key, dex_base_settings, cum_spend):
    eval_id = item["eval_item_id"]
    arm_dir = Path(f"/tmp/oa_v21_diag_{eval_id}")
    os.environ["XDG_DATA_HOME"] = str(arm_dir / "data")
    os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")
    orch = None
    worker = None
    try:
        agent_id = prepare_sandbox(arm_dir, eval_id, api_key, dex_base_settings)
        agent_dir = arm_dir / "data/agents" / agent_id
        orch_in = HeadlessEvalOrchestrator(agent_id)
        ingest(orch_in, item["sessions"])
        del orch_in
        gc.collect()
        write_traj(agent_dir, item["sessions"])

        orch = HeadlessEvalOrchestrator(agent_id)
        all_decls = orch.cerebrum.get_all_tool_declarations()
        allowed = [d for d in all_decls if d["name"].startswith(("MemPalace_", "Trajectory_")) or d["name"] in ("System_read_manual", "System_contemplate")]
        sys_prompt, _, _ = orch.build_system_prompt(tools=allowed)
        sys_hash_pre = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()
        priming_hint = orch.mempalace_manager.prime_for_input(item["question"]) or ""
        sys_hash_post = hashlib.sha256(orch.system_prompt.encode("utf-8")).hexdigest()

        from core.openrouter_worker import OpenRouterWorker
        from core.session_cache import has_fake_tool_invocation_text

        worker = OpenRouterWorker(agent_id=agent_id)
        orch.gemini_worker = worker
        orig_create = worker.client.chat.completions.create
        api_calls = []

        def traced_create(*args, **kwargs):
            if cum_spend[0] >= HARD_CAP_USD:
                raise RuntimeError("HARD_CAP_EXCEEDED")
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
                    threading.Thread(target=lambda: (time.sleep(0.02), worker.send_prompt("[System Error: ZERO native tool calls received. Re-invoke native tool(s) or answer directly.]")), daemon=True).start()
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
        worker.start_session(sys_prompt, tools=allowed)

        parts = [
            "[CHANNEL: HEADLESS_EVAL_TEXT]\n"
            "Note: Speaker tools are disabled in this headless text session. Search or inspect your MemPalace memory drawers as needed to verify facts and dates before answering; if the user's history does not contain the answer or the premise is unsubstantiated in memory, state clearly that the information is not in your records rather than guessing. Once ready, output your concise final answer directly as plain text with zero tool calls."
        ]
        if priming_hint:
            parts.append(priming_hint.strip())
        parts.append(f"[Current Date/Time: {item['question_date']}]\n[User]: {item['question']}")

        t0 = time.monotonic()
        worker.send_prompt("\n\n".join(parts))
        finished = done.wait(timeout=120.0)
        wall = round(time.monotonic() - t0, 2)
        if not finished:
            st["error"] = "TIMEOUT"
        worker.stop_session()

        cost = sum(float((r.get("chunk_usage") or {}).get("cost", 0.0) or 0.0) for r in api_calls)
        ptoks = sum(int((r.get("chunk_usage") or {}).get("prompt_tokens", 0) or 0) for r in api_calls)
        return {
            "eval_item_id": eval_id,
            "status": "ok" if (finished and not st["error"]) else "error",
            "error": st["error"],
            "kv_cache_invariant": (sys_hash_pre == sys_hash_post),
            "priming_fired": bool(priming_hint),
            "priming_chars": len(priming_hint),
            "priming_full": priming_hint,
            "rounds": st["rounds"],
            "tool_call_count": len(st["tool_trace"]),
            "tool_trace": st["tool_trace"],
            "prompt_tokens": ptoks,
            "cost_usd": round(cost, 6),
            "wall_s": wall,
            "final_answer": st["final_text"],
        }
    finally:
        try:
            if worker is not None:
                worker.stop_session()
        except Exception:
            pass
        del worker, orch
        try:
            from chromadb.api.client import SharedSystemClient
            for s_obj in list(SharedSystemClient._identifier_to_system.values()):
                try: s_obj.stop()
                except Exception: pass
            SharedSystemClient._identifier_to_system.clear()
        except Exception:
            pass
        try:
            from mempalace.backends import chroma as _mp_chroma
            for attr in ("_CLIENTS", "_CLIENT_CACHE", "_clients"):
                c = getattr(_mp_chroma, attr, None)
                if isinstance(c, dict):
                    c.clear()
        except Exception:
            pass
        gc.collect()
        shutil.rmtree(arm_dir, ignore_errors=True)


def main():
    pre = dex_sig()
    api_key = read_openrouter_key()
    dex_settings = json.loads((DEX_PROD_DIR / "settings.json").read_text(encoding="utf-8"))
    scrubbed = {x["eval_item_id"]: x for x in json.loads((HELDOUT36_DIR / "heldout_36_scrubbed_inputs.json").read_text(encoding="utf-8"))}
    sealed = {x["eval_item_id"]: x for x in json.loads((HELDOUT36_DIR / "heldout_36_sealed_key.json").read_text(encoding="utf-8"))}

    cum_spend = [0.0]
    results = []
    for eid in TARGET_IDS:
        print(f"Running v2.1 diagnostic on {eid}...", flush=True)
        res = run_item(scrubbed[eid], api_key, dex_settings, cum_spend)
        gold = sealed[eid]
        res["question_type"] = gold["question_type"]
        res["question"] = gold["question"]
        res["gold_answer"] = gold["answer"]
        results.append(res)
        print(f"  {eid} ({gold['question_type']}): tools={res['tool_call_count']} rounds={res['rounds']} prime={res['priming_fired']} ({res['priming_chars']} chars) cost=${res['cost_usd']:.4f} wall={res['wall_s']}s", flush=True)
        print(f"  GOLD: {str(gold['answer'])[:180]}", flush=True)
        print(f"  PRED: {res['final_answer'][:240]}\n", flush=True)

    post = dex_sig()
    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_cost_usd": round(cum_spend[0], 6),
        "dex_authoritative_state_unchanged": (pre == post),
        "results": results,
    }
    (OUT_DIR / "diagnostic_v2_1_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DIAGNOSTIC DONE. Total cost=${cum_spend[0]:.4f}, dex_unchanged={pre == post}", flush=True)


if __name__ == "__main__":
    main()
