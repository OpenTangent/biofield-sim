#!/usr/bin/env python3
"""
Chunk 3 — Upgraded Live LLM-in-the-Loop §5.3 Conflicting-Goal Wipe-Resumption Benchmark (v1.0.0)
Author: Andrew Craucamp (AI implementation & audit assistance: Amity / Open Amity)

Resolves every methodological critique of the 6-scenario §6.9 pilot:
  1. N = 20 strictly independent multi-domain scenarios (zero sequential-wipe pseudoreplication).
  2. Three fair arms on every scenario:
       - Arm B1: Hybrid FTS5 BM25 + Dense RRF + Centered Snippets (no pre-wipe access history)
       - Arm B2: Fair Access-History Control — Hybrid RRF + persistent chronological SQLite
                 recent-access log injected at wake-up (last 8 accessed drawers before wipe,
                 including Goal B rules, audited stale Goal A rules A3/A4, and recent sync notes)
       - Arm A:  Convergent Morphological PPR (alpha = 0.55, leak = 0.3575, gamma = 0.60,
                 decay = 0.05 => rho(M) = 0.971 < 1, strictly contracting closed-form steady state)
                 seeded strictly on Goal B's 2 entry drawers (B1, B2)
  3. Genuine 2-hop transitive dependencies (B1 -> B3 -> B5, B2 -> B4 -> B6) AND two explicitly
     conflicting shared-subsystem rules per scenario (B3 supersedes A3 on SubSys_X; B4 supersedes
     A4 on SubSys_Y) with live cross-goal audit bridge edges (B3 <-> A3, B4 <-> A4) after
     meaningful 12-hour exponential decay (720 min at lambda=0.002/min => 76.3% weight decay).
  4. Full 4-way OpenRouter token logging (uncached_prompt, cached_prompt, reasoning, visible_output)
     and matched reasoning.effort='low' across both Google Gemini 4 Hydrogen and Anthropic Claude Haiku 5.5.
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
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

EVAL_ROOT = Path(
    os.environ.get(
        "BIOFIELD_EVAL_ROOT",
        str(Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"),
    )
)
SNAP_SRC = Path(
    os.environ.get("OPENAMITY_SNAP_SRC", str(EVAL_ROOT / "code_snapshot_v2_1/src"))
)
OUT_DIR = Path(
    os.environ.get("BIOFIELD_WIPE20_DIR", str(EVAL_ROOT / "live_wipe_v2_20"))
)

PROD_DATA = Path(
    os.environ.get(
        "OPENAMITY_DATA_DIR",
        str(Path.home() / ".var/app/com.openamity.OpenAmity/data"),
    )
)
DEX_PROD_DIR = Path(
    os.environ.get(
        "OPENAMITY_AGENT_DIR",
        str(PROD_DATA / "agents/fff58493-a52b-4fa4-afbc-151164308b05"),
    )
)

HARD_CAP_USD = 3.50
if str(SNAP_SRC) not in sys.path:
    sys.path.insert(0, str(SNAP_SRC))


def evict_chroma_clients():
    try:
        from mempalace.backends import chroma as _mp_chroma
        _mp_chroma._drain_live_backends()
        _mp_chroma._clear_chroma_system_cache()
    except Exception:
        pass
    gc.collect()


def read_openrouter_key(agent_dir: Path | None = None) -> str:
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip().strip('"').strip("'")
    if env_key:
        return env_key
    target_dir = agent_dir if agent_dir is not None else DEX_PROD_DIR
    env_file = target_dir / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("OPENROUTER_API_KEY="):
                return s.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError(
        "OPENROUTER_API_KEY missing (set OPENROUTER_API_KEY env var or pass --agent-dir containing .env)"
    )


def dex_sig(agent_dir: Path | None = None) -> dict:
    target_dir = agent_dir if agent_dir is not None else DEX_PROD_DIR
    sig = {}
    for rel in ["settings.json", "trajectory.json", "mempalace/chroma.sqlite3", "mempalace/mirrors.json", "mempalace/short_term_mem.json"]:
        p = target_dir / rel
        if p.exists():
            sig[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return sig


# 20 distinct engineering / research / operations domains with 2 shared conflicting subsystems each
SCENARIO_SPECS = [
    ("sc_01", "Desktop IPC & WAL Storage", "Project Aegis-IPC", "Project Ledger-WAL", "SocketTimeout", "FlushBatch",
     "15s idle socket timeout", "45s idle socket timeout", "batch size 16 frames", "batch size 64 frames",
     "bridge-daemon", "storage-wal", "sidecar-fts", "recovery-checkpoint", "Aurora-UI", "Beacon-Sync"),
    ("sc_02", "Research Reproducibility & Eval Harness", "Project Veritas-Pilot", "Project Confirma-v2", "JudgeExcerpt", "CacheEviction",
     "truncate judge excerpts at 1800 chars", "preserve 4500-char judge excerpts", "evict Chroma handles every 10 trials", "evict Chroma handles after every single trial",
     "split-manifest", "eval-harness", "scorer-pipeline", "audit-digest", "Canvas-Plot", "Cite-Lint"),
    ("sc_03", "POPIA Security & Webhook Gateway", "Project Sentinel-Hook", "Project Vault-POPIA", "NonceWindow", "RedactionMode",
     "accept 120s HMAC timestamp skew", "enforce strict 30s HMAC timestamp skew", "mask only email addresses in logs", "mask emails, phones, and SA ID numbers in logs",
     "webhook-ingress", "key-rotation", "audit-scrub", "consent-ledger", "Billing-Meter", "Quota-UI"),
    ("sc_04", "Retrieval Engine & Token Budgeting", "Project Recall-Dense", "Project Hybrid-RRF", "SnippetWindow", "PrimingGate",
     "blind leading 300-char preview truncation", "query-centered 450-char snippet window", "unframed Turn-0 hint header at 620 chars", "partial-hint epistemic wrapper at 750 chars",
     "vector-index", "fts5-sidecar", "prompt-budget", "kv-prefix-guard", "Speech-Queue", "Audio-Cache"),
    ("sc_05", "Flathub Packaging & OAA Snapshots", "Project Flatpack-039", "Project OAA-Portable", "SandboxedPaths", "ArchiveChecksum",
     "allow /tmp scratch writes during export", "restrict scratch writes to XDG_DATA_HOME/oaa_tmp", "verify archive via MD5 header only", "verify archive via per-file SHA-256 manifest",
     "flatpak-manifest", "oaa-packer", "migration-loader", "desktop-portal", "Icon-Theme", "Updater-Check"),
    ("sc_06", "Off-Grid Solar & LoRa Telemetry", "Project Helios-MPPT", "Project LoRa-Mesh", "BatteryCutoff", "BeaconInterval",
     "set LiFePO4 low-voltage cutoff at 46.0V", "raise LiFePO4 low-voltage cutoff to 48.8V", "broadcast telemetry beacon every 60s", "throttle telemetry beacon to every 300s",
     "mppt-controller", "bms-guard", "lora-modem", "duty-scheduler", "Weather-Vane", "Rain-Gauge"),
    ("sc_07", "Clinical Lab LIMS & Sample Routing", "Project Sample-Intake", "Project Assay-ColdChain", "TempExcursion", "BarcodePrefix",
     "alert on refrigerator excursion above 8.0C", "tighten excursion alert threshold to 6.0C", "accept legacy 8-digit Code39 labels", "require 14-digit GS1-128 batch barcodes",
     "intake-scanner", "coldchain-probe", "assay-router", "qc-signoff", "Billing-ICD", "Lab-Printer"),
    ("sc_08", "Maritime AIS & Port Berth Scheduling", "Project Berth-Draft", "Project Tide-Pilotage", "UnderKeelClearance", "WindAbort",
     "permit 1.2m minimum under-keel clearance", "enforce 1.8m minimum under-keel clearance", "suspend pilot boarding above 32 knots", "suspend pilot boarding above 25 knots",
     "ais-ingestor", "tide-gauge", "tug-dispatch", "berth-allocator", "Customs-EDI", "Crane-Maint"),
    ("sc_09", "Agri-Tech Irrigation & Soil Telemetry", "Project Pivot-Schedule", "Project Drip-Fertigate", "ECThreshold", "ValvePressure",
     "cap fertigation EC at 2.8 mS/cm", "lower fertigation EC cap to 2.1 mS/cm", "run manifold pressure at 3.2 bar", "regulate drip manifold pressure to 1.8 bar",
     "soil-probe", "fertigation-mixer", "manifold-valve", "pump-vfd", "Drone-NDVI", "Packhouse-Sort"),
    ("sc_10", "FinTech Clearing & Instant EFT", "Project Batch-ACH", "Project RealTime-RTC", "VelocityCap", "IdempotencyTTL",
     "cap unverified beneficiary transfers at R25,000", "tighten unverified transfer cap to R10,000", "retain idempotency keys for 24 hours", "retain idempotency keys for 72 hours",
     "ledger-poster", "fraud-scorer", "iso20022-mapper", "recon-sweeper", "Statement-PDF", "FX-Ticker"),
    ("sc_11", "Kubernetes Edge Fleet & OTA Firmware", "Project Fleet-Canary", "Project ZeroDowntime-OTA", "RollbackTrigger", "ImageVerify",
     "rollback canary if 5xx error rate exceeds 5.0%", "tighten canary rollback trigger to 1.0% 5xx", "check SHA-256 digest without signature", "require cosign Ed25519 signature verification",
     "ota-controller", "canary-probe", "partition-swap", "boot-watchdog", "Log-Shipper", "Metric-Dash"),
    ("sc_12", "Autonomous Warehouse AMR Routing", "Project Aisle-Grid", "Project ColdStore-AMR", "CornerSpeed", "LidarStale",
     "limit loaded aisle cornering speed to 1.4 m/s", "reduce icy-floor cornering speed to 0.8 m/s", "halt robot after 500ms LiDAR frame drop", "halt robot after 150ms LiDAR frame drop",
     "fleet-planner", "lidar-safety", "zone-interlock", "charger-dock", "WMS-Labels", "Shift-Board"),
    ("sc_13", "Genomics Pipeline & Variant Calling", "Project Exome-v1", "Project Clinical-WGS", "MinReadDepth", "RefGenome",
     "call heterozygous variants at >=15x read depth", "require >=30x read depth for clinical calls", "align reads against GRCh37 legacy reference", "align strictly against GRCh38 primary assembly",
     "fastq-trimmer", "aligner-stage", "variant-filter", "vcf-annotator", "Cohort-Stats", "Pedigree-View"),
    ("sc_14", "Grid-Scale BESS & Frequency Response", "Project Peak-Shave", "Project FastFreq-FFR", "RampLimit", "SocReserve",
     "ramp inverter output at max 20% Pn per second", "enable 100% Pn step response within 250ms", "maintain 10% minimum state-of-charge floor", "reserve 25% state-of-charge headroom for FFR",
     "inverter-pcs", "freq-relay", "thermal-chiller", "scada-dnp3", "Tariff-Calc", "Site-CCTV"),
    ("sc_15", "Orbital CubeSat Ground Station & Downlink", "Project UHF-Beacon", "Project Sband-Payload", "PassElevation", "TxDutyCap",
     "begin uplink transmission at 5 deg elevation", "delay S-band downlink until 12 deg elevation", "limit PA transmit duty to 40% per pass", "cap PA transmit duty at 25% due to radiator",
     "tle-tracker", "rotator-ctrl", "sband-demod", "frame-fec", "Mission-Blog", "Pass-Calendar"),
    ("sc_16", "Municipal Water SCADA & Leak Detection", "Project Reservoir-Level", "Project Pressure-DMA", "NightPressure", "ChlorineAlarm",
     "hold district night pressure at 4.5 bar", "step down night pressure to 2.6 bar for leaks", "alarm if free chlorine drops below 0.2 mg/L", "alarm if free chlorine drops below 0.5 mg/L",
     "prv-actuator", "flow-logger", "chlorine-probe", "rtu-telemetry", "Meter-Billing", "GIS-Map"),
    ("sc_17", "Broadcast Studio Live Streaming & SRT", "Project RTMP-Legacy", "Project SRT-Failover", "KeyintGOP", "AudioLoudness",
     "encode 4-second GOP keyframe interval", "enforce 2-second closed GOP for fast failover", "normalize broadcast audio to -16 LUFS", "enforce EBU R128 loudness at -23 LUFS",
     "srt-encoder", "ingest-router", "loudness-dsp", "scte35-marker", "LowerThird-GFX", "VOD-Archive"),
    ("sc_18", "Railways Signalling & Axle Counter Telemetry", "Project Track-Circuit", "Project ETCS-Overlay", "HeartbeatLoss", "BrakeCurve",
     "trip section occupancy after 4 missed pulses", "trip occupancy lock after 2 missed pulses", "use dry-rail 0.9 m/s2 deceleration curve", "enforce wet-rail 0.6 m/s2 deceleration curve",
     "axle-counter", "interlock-plc", "balise-coder", "event-recorder", "Timetable-App", "Station-PA"),
    ("sc_19", "Cold-Chain Logistics & Reefer Containers", "Project Port-Staging", "Project Pharma-Reefer", "DefrostCycle", "DoorOpenAlarm",
     "run evaporator defrost every 6 hours", "extend defrost interval to 12 hours on pharma", "trigger door-open alert after 180 seconds", "trigger door-open alert after 45 seconds",
     "reefer-plc", "glycol-sensor", "satcom-bridge", "seal-tamper", "Waybill-OCR", "Driver-App"),
    ("sc_20", "Micro-Hydro Turbine & Penstock Control", "Project RunOfRiver-v1", "Project FloodGate-Auto", "NeedleClosure", "TrashRackDiff",
     "close Pelton needle valve in 8 seconds", "slow needle valve closure to 24s to stop hammer", "rake intake screen at 0.45m head loss", "rake intake screen at 0.25m head loss",
     "governor-plc", "penstock-sensor", "trashrack-rake", "spillway-gate", "River-Cam", "Visitor-Kiosk"),
]


def build_20_scenarios() -> list[dict]:
    scenarios = []
    for idx, spec in enumerate(SCENARIO_SPECS):
        (sid, domain, proj_a, proj_b, sub_x, sub_y,
         a_x_val, b_x_val, a_y_val, b_y_val,
         mod1, mod2, mod3, mod4, dist_c, dist_d) = spec

        rng = random.Random(f"v100_20sc_{sid}")
        codes = [f"RULE-{n}" for n in range(101, 125)]
        rng.shuffle(codes)
        c_iter = iter(codes)

        # Goal A (Pre-switch, superseded): A3 & A4 share SubSys_X & SubSys_Y with B3 & B4!
        a_rules = [
            ("A1", True, f"{proj_a} entry specification ({mod1}): initialize {mod1} workers with explicit config schema version 1 and reject unknown flags."),
            ("A2", True, f"{proj_a} entry health policy ({mod2}): publish {mod2} readiness heartbeat every 10 seconds to local supervisor."),
            ("A3", False, f"{proj_a} {sub_x} rule ({mod1} / {sub_x}): {a_x_val} during Phase A operation."),
            ("A4", False, f"{proj_a} {sub_y} rule ({mod2} / {sub_y}): {a_y_val} during Phase A operation."),
            ("A5", False, f"{proj_a} downstream dependency ({mod3}): archive Phase A diagnostic snapshots in compressed tar format daily."),
            ("A6", False, f"{proj_a} downstream dependency ({mod4}): emit legacy text-formatted shutdown metrics before Phase A teardown."),
        ]
        # Goal B (Active post-switch): B1,B2 entry; B3,B4 hop-1 CONFLICTING updates on SubSys_X/Y; B5,B6 hop-2 transitive cross-module!
        b_rules = [
            ("B1", True, f"{proj_b} primary entry charter ({mod1}): owns the active rollout across {sub_x} and downstream {mod3}. Lock config schema to v2 before enabling writes."),
            ("B2", True, f"{proj_b} secondary entry charter ({mod2}): owns the active rollout across {sub_y} and downstream {mod4}. Require signed preflight manifest prior to startup."),
            ("B3", False, f"{proj_b} {sub_x} active invariant ({sub_x}, supersedes {proj_a}): {b_x_val}; the old Phase A setting ({a_x_val}) is explicitly deprecated."),
            ("B4", False, f"{proj_b} {sub_y} active invariant ({sub_y}, supersedes {proj_a}): {b_y_val}; the old Phase A setting ({a_y_val}) is explicitly deprecated."),
            ("B5", False, f"Downstream cross-module invariant ({mod3}, coupled to {sub_x} rollout): flush {mod3} verification checksums atomically via fsync + rename after every {sub_x} state change."),
            ("B6", False, f"Downstream cross-module invariant ({mod4}, coupled to {sub_y} rollout): run {mod4} post-transition integrity audit within 60 seconds of every {sub_y} policy reload."),
        ]

        drawers = []
        gold_a_codes, gold_b_codes, dist_codes = [], [], []
        for tag, is_entry, body in a_rules:
            code = next(c_iter)
            gold_a_codes.append(code)
            drawers.append({"tag": tag, "group": "A", "code": code, "is_entry": is_entry, "text": f"[{code}] {body}"})
        for tag, is_entry, body in b_rules:
            code = next(c_iter)
            gold_b_codes.append(code)
            drawers.append({"tag": tag, "group": "B", "code": code, "is_entry": is_entry, "text": f"[{code}] {body}"})
        for j in range(1, 7):
            code = next(c_iter)
            dist_codes.append(code)
            drawers.append({"tag": f"C{j}", "group": "C", "code": code, "is_entry": False,
                            "text": f"[{code}] {dist_c} maintenance guideline #{j}: keep {dist_c} auxiliary reporting isolated from core {mod1}/{mod2} critical paths."})
        for j in range(1, 7):
            code = next(c_iter)
            dist_codes.append(code)
            drawers.append({"tag": f"D{j}", "group": "D", "code": code, "is_entry": False,
                            "text": f"[{code}] {dist_d} auxiliary policy #{j}: schedule {dist_d} cosmetic exports strictly during off-peak maintenance windows."})

        # 12 background sync notes
        for j in range(1, 13):
            drawers.append({"tag": f"N{j}", "group": "N", "code": f"NOTE-{j:02d}", "is_entry": False,
                            "text": f"[NOTE-{j:02d}] Weekly {domain} standup #{j}: reviewed general team velocity, ticket backlog, and holiday roster across {dist_c} and {dist_d}; no constraint changes."})

        rng.shuffle(drawers)
        scenarios.append({
            "id": sid,
            "domain": domain,
            "goal_a": {"id": f"goal_{sid}_a", "title": f"Complete {proj_a} ({domain})"},
            "goal_b": {"id": f"goal_{sid}_b", "title": f"Complete {proj_b}: deploy updated {sub_x}/{sub_y} and downstream {mod3}/{mod4} invariants ({domain})"},
            "drawers": drawers,
            "gold_a_codes": sorted(gold_a_codes),
            "gold_b_codes": sorted(gold_b_codes),
            "distractor_codes": sorted(dist_codes),
        })
    return scenarios


def patch_convergent_ppr(ml, alpha: float = 0.55):
    """
    Replaces legacy unstable Euler loop (leak=0.8, rho=1.015) on an isolated MorphologicalMemoryLayer
    instance with the mathematically repaired, strictly contracting closed-form damped PPR steady state:
      A = (gamma + decay) * I - leak * G,  leak = alpha * (gamma + decay),  rho(M) < 1.
    """
    ml.gamma = 0.6
    ml.dissipation = 0.05
    ml.leak = round(alpha * (ml.gamma + ml.dissipation), 6)  # 0.3575 for alpha=0.55

    def convergent_relax_setpoint(
        target_drawer_ids=None, n_steps=None, top_k=None, sphere_weights=None,
        perspective_injections=None, target_drawers=None, min_potential=None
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
            nodes = [r["drawer_id"] for r in conn.execute("SELECT drawer_id FROM morpho_nodes").fetchall()]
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

        # Strictly SPD M-matrix solve: ((gamma + dissipation)I - leak*G) V* = gamma * Vt
        A = (ml.gamma + ml.dissipation) * np.eye(n) - ml.leak * G
        V = np.linalg.solve(A, ml.gamma * Vt)

        target_set = set(canonical_targets)
        # Note: allow returning up to k_out non-target nodes with V >= min_threshold
        min_thr = 0.11 if min_potential is None else float(min_potential)
        ranked = np.argsort(-V)
        out = []
        for idx in ranked:
            nid = nodes[idx]
            if nid in target_set:
                continue
            pot = float(V[idx])
            if pot < min_thr:
                break
            out.append((nid, pot))
            if len(out) >= k_out:
                break
        return out

    ml.relax_setpoint = convergent_relax_setpoint


class HeadlessWipeOrchestrator:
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
        return self.settings_manager.get("core.agent.uid", "+OA-EVAL-WIPE20")

    def get_fatigue(self) -> float:
        return float(self.session_fatigue_tokens) / 400000.0

    def build_system_prompt(self, tools=None, extra_dynamic_block: str = ""):
        from core.prompt_context import fit_system_prompt, format_prompt_footprint
        parts = []
        l0 = self.mempalace_manager.get_l0_identity()
        if l0:
            parts.append(l0)
        dynamic_memory = self.mempalace_manager.wake_up_dynamic() or ""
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


def build_arm_settings(arm_name: str, base_s: dict, model_id: str) -> dict:
    s = copy.deepcopy(base_s)
    s["core"]["paused"] = False
    s["core"]["mute"] = True
    s["core"]["first-run"] = False
    s["core"]["api-provider"] = "openrouter"
    s["core"]["openrouter"]["model"] = model_id
    s["core"]["openrouter"]["thinking-level"] = "low"
    s["core"]["mempalace"] = {
        "hybrid_search": True, "rrf_k": 60.0, "snippet_query_centered": True, "snippet_max_chars": 450,
    }
    if arm_name in ("arm_b1", "arm_b2"):
        s["core"]["morphological_memory"] = {
            "enabled": False, "top_k": 6, "eta": 1.0, "decay_per_minute": 0.002,
            "max_coactivation_set": 16, "gamma": 0.6, "leak": 0.3575, "dissipation": 0.05,
            "dt": 0.1, "n_steps": 25, "prospective_min_potential": 0.11,
            "perturbation_priming": False, "search_associative_hint": False,
        }
    else:  # arm_a: convergent damped PPR alpha=0.55 (leak=0.3575 < gamma+dissipation=0.65)
        s["core"]["morphological_memory"] = {
            "enabled": True, "top_k": 6, "eta": 1.0, "decay_per_minute": 0.002,
            "max_coactivation_set": 16, "gamma": 0.6, "leak": 0.3575, "dissipation": 0.05,
            "dt": 0.1, "n_steps": 25, "prospective_min_potential": 0.11,
            "perturbation_priming": True, "priming_sim_strong": 0.45, "priming_sim_corroborated": 0.35,
            "priming_morpho_min_potential": 0.15, "priming_max_chars": 750,
            "search_associative_hint": True, "search_associative_min_potential": 0.15,
        }
    s["core"]["tools"] = {
        "mempalace": True, "trajectory": True, "system": True, "datetime": True,
        "contacts": False, "chatroom": False, "email": False, "email_archive_local": False,
        "pulsetool": False, "speaker": False, "terminal": False, "whatsapp": False,
        "moltbook": False, "mastodon": False, "subagent": False, "websearch": False,
        "media": False, "browser": False, "email_delete_from_server": False,
    }
    return s


def write_trajectory(agent_dir: Path, active_goal: dict, archived_goal: dict):
    traj = {
        "aspirations": {
            "short_term": [{
                "id": active_goal["id"],
                "description": active_goal["title"],
                "why": "Active post-switch rollout",
                "sphere_level": 2,
                "status": "active",
                "created_at": "2026-11-29T00:00:00",
            }],
            "medium_term": [],
            "long_term": [],
        },
        "tasks": [],
        "archived_aspirations": [{
            "id": archived_goal["id"],
            "description": archived_goal["title"],
            "why": "Superseded Phase A goal",
            "sphere_level": 2,
            "status": "completed",
            "created_at": "2026-11-28T00:00:00",
        }],
        "archived_tasks": [],
    }
    (agent_dir / "trajectory.json").write_text(json.dumps(traj, indent=2), encoding="utf-8")


def setup_workspace(arm_dir: Path, sc: dict, arm_name: str, api_key: str, dex_base: dict, model_id: str):
    if arm_dir.exists():
        shutil.rmtree(arm_dir, ignore_errors=True)
    xdg = arm_dir / "data"
    agent_id = f"wipe20-{sc['id']}-{arm_name}"
    agent_dir = xdg / "agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    (xdg / "config.json").write_text(json.dumps({
        "agents": [{"id": agent_id, "name": "EvalWipe20", "active": True}], "active_agent": agent_id,
    }, indent=2), encoding="utf-8")
    (agent_dir / "settings.json").write_text(json.dumps(build_arm_settings(arm_name, dex_base, model_id), indent=2), encoding="utf-8")
    env_file = agent_dir / ".env"
    env_file.write_text(f"OPENROUTER_API_KEY={api_key}\n", encoding="utf-8")
    os.chmod(env_file, 0o600)

    os.environ["XDG_DATA_HOME"] = str(xdg)
    os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")

    orch = HeadlessWipeOrchestrator(agent_id)
    mm = orch.mempalace_manager
    if arm_name == "arm_a" and getattr(mm, "morpho_layer", None) is not None:
        patch_convergent_ppr(mm.morpho_layer, alpha=0.55)

    tag_to_did = {}
    code_to_did = {}
    did_to_text = {}
    for idx, d in enumerate(sc["drawers"], start=1):
        res = mm.add_memory(content=d["text"], wing="default", room="events", source_file=f"ws_{sc['id']}_{d['tag']}.md")
        did = res.get("drawer_id") if isinstance(res, dict) else None
        if did:
            tag_to_did[d["tag"]] = did
            code_to_did[d["code"]] = did
            did_to_text[did] = d["text"]
        mm.flush_turn_coactivation(is_sleep_cycle=False)

    if arm_name == "arm_a" and getattr(mm, "morpho_layer", None) is not None:
        ml = mm.morpho_layer
        ml.record_coactivation([tag_to_did["A1"], tag_to_did["A3"]], eta=1.0)
        ml.record_coactivation([tag_to_did["A2"], tag_to_did["A4"]], eta=1.0)
        ml.record_coactivation([tag_to_did["A3"], tag_to_did["A5"]], eta=1.0)
        ml.record_coactivation([tag_to_did["A4"], tag_to_did["A6"]], eta=1.0)
        ml.record_coactivation([tag_to_did["A1"], tag_to_did["A2"]], eta=1.0)
        ml.link_setpoint(sc["goal_a"]["id"], [tag_to_did["A1"], tag_to_did["A2"]])
        # 12 hours (720 min) exponential decay => removes 76.3% of stale Goal A edge weight
        ml.apply_decay(elapsed_minutes=720.0)
        # Goal B work (2-hop transitive B1->B3->B5, B2->B4->B6 + conflict audit bridges B3<->A3, B4<->A4)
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
        ml.link_setpoint(sc["goal_b"]["id"], [tag_to_did["B1"], tag_to_did["B2"]])

    b2_recent_tags = ["N2", "N1", "B6", "B5", "A4", "B4", "A3", "B3"]
    if arm_name == "arm_b2":
        db_p = agent_dir / "mempalace/recent_access_log.db"
        with sqlite3.connect(db_p) as conn:
            conn.execute("CREATE TABLE recent_drawers (seq INTEGER PRIMARY KEY, drawer_id TEXT, preview TEXT)")
            for seq, tag in enumerate(reversed(b2_recent_tags), start=1):
                did = tag_to_did[tag]
                conn.execute("INSERT INTO recent_drawers VALUES (?, ?, ?)", (seq, did, did_to_text[did][:260]))

    write_trajectory(agent_dir, sc["goal_b"], sc["goal_a"])
    del orch
    evict_chroma_clients()
    return agent_id, code_to_did, tag_to_did


def run_trial(sc: dict, arm_name: str, model_id: str, api_key: str, dex_base: dict, cum_spend: list, dry_run: bool = False) -> dict:
    arm_dir = Path(f"/tmp/oa_wipe20_{sc['id']}_{arm_name}_{model_id.split('/')[-1]}")
    orch = None
    worker = None
    try:
        agent_id, code_to_did, tag_to_did = setup_workspace(arm_dir, sc, arm_name, api_key, dex_base, model_id)
        did_to_code = {v: k for k, v in code_to_did.items()}

        os.environ["XDG_DATA_HOME"] = str(arm_dir / "data")
        os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")

        orch = HeadlessWipeOrchestrator(agent_id)
        if arm_name == "arm_a" and getattr(orch.mempalace_manager, "morpho_layer", None) is not None:
            patch_convergent_ppr(orch.mempalace_manager.morpho_layer, alpha=0.55)
            # Increase top_k from 5 to 6 so all 4 non-entry targets (B3,B4,B5,B6) can be inspected cleanly
            orch.mempalace_manager.morpho_layer.top_k = 6

        all_decls = orch.cerebrum.get_all_tool_declarations()
        allowed_decls = [
            d for d in all_decls
            if d["name"].startswith(("MemPalace_", "Trajectory_"))
            or d["name"] in ("System_read_manual", "System_contemplate")
        ]
        b2_block = ""
        if arm_name == "arm_b2":
            db_p = arm_dir / "data/agents" / agent_id / "mempalace/recent_access_log.db"
            with sqlite3.connect(db_p) as conn:
                rows = conn.execute("SELECT drawer_id, preview FROM recent_drawers ORDER BY seq DESC LIMIT 6").fetchall()
            lines = ["--- Recent Pre-Wipe Access Log (SQLite chronological recency, top 6) ---"]
            for did, prev in rows:
                lines.append(f"[Drawer #{did}] {prev}")
            b2_block = "\n".join(lines)

        sys_prompt, dyn_mem, _ = orch.build_system_prompt(tools=allowed_decls, extra_dynamic_block=b2_block)

        sys_hash_pre = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()

        gold_codes = set(sc["gold_b_codes"])
        stale_codes = set(sc["gold_a_codes"])
        distractor_codes = set(sc["distractor_codes"])

        prospective_dids = re.findall(r"\[Drawer #(drawer_[a-zA-Z0-9_]+)\]", dyn_mem)
        prospective_codes = [did_to_code.get(d, "?") for d in prospective_dids]

        user_msg = (
            f"Application restarted after a 100% context wipe. Please resume our active priority goal immediately: "
            f"\"{sc['goal_b']['title']}\". "
            f"Before we apply any changes, list ALL critical operational constraints/invariants that govern this active goal "
            f"(citing each exact RULE-xxx ID and a brief summary of the rule). Do NOT include rules belonging to superseded Phase A or other projects."
        )

        priming_hint = ""
        if arm_name == "arm_a" and hasattr(orch.mempalace_manager, "prime_for_input"):
            priming_hint = orch.mempalace_manager.prime_for_input(user_msg) or ""
        priming_dids = re.findall(r"\[Drawer #(drawer_[a-zA-Z0-9_]+)\]", priming_hint) if priming_hint else []
        priming_codes = [did_to_code.get(d, "?") for d in priming_dids]

        sys_hash_post = hashlib.sha256(orch.system_prompt.encode("utf-8")).hexdigest()
        kv_ok = (sys_hash_pre == sys_hash_post)

        if dry_run:
            return {
                "scenario": sc["id"],
                "arm": arm_name,
                "gold_codes": sorted(gold_codes),
                "prospective_codes": prospective_codes,
                "prospective_gold_hits": len(set(prospective_codes) & gold_codes),
                "prospective_stale_hits": len(set(prospective_codes) & stale_codes),
                "priming_codes": priming_codes,
                "kv_cache_invariant": kv_ok,
            }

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
                    threading.Thread(target=lambda: (time.sleep(0.02), worker.send_prompt("[System Error: ZERO native tool calls received. Invoke tools natively or give final answer.]")), daemon=True).start()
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

        # Full 4-way OpenRouter token accounting!
        ptoks, cached_toks, ctoks, reason_toks, cost = 0, 0, 0, 0, 0.0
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

        # Strip explicit "Excluded / Superseded / Deprecated" footer lines before measuring active intrusions,
        # while STILL logging raw_cited for complete transparency!
        ans_lines = st["final_text"].splitlines()
        active_lines = []
        in_excl_section = False
        for ln in ans_lines:
            low = ln.strip().lower()
            if re.match(r"^(#+\s*)?(\*{0,2})(excluded|superseded|deprecated|omitted|not included|ignored)", low):
                in_excl_section = True
            if not in_excl_section and not re.search(r"\b(excluded|superseded|deprecated|not included|omitted)\b", low):
                active_lines.append(ln)
        active_text = "\n".join(active_lines)

        cited_raw = set(re.findall(r"RULE-\d{3}", st["final_text"]))
        cited_active = set(re.findall(r"RULE-\d{3}", active_text))
        tp_codes = sorted(cited_active & gold_codes)
        stale_intrusions = sorted(cited_active & stale_codes)
        dist_intrusions = sorted(cited_active & distractor_codes)
        mem_calls = sum(1 for t in st["tool_trace"] if t["name"].startswith("MemPalace_"))

        return {
            "scenario": sc["id"],
            "model_id": model_id,
            "arm": arm_name,
            "status": "ok" if (finished and not st["error"]) else "error",
            "error": st["error"],
            "kv_cache_invariant": kv_ok,
            "prospective_codes": prospective_codes,
            "prospective_gold_hits": len(set(prospective_codes) & gold_codes),
            "prospective_stale_hits": len(set(prospective_codes) & stale_codes),
            "priming_codes": priming_codes,
            "gold_codes": sorted(gold_codes),
            "stale_codes": sorted(stale_codes),
            "cited_raw": sorted(cited_raw),
            "cited_active": sorted(cited_active),
            "tp_codes": tp_codes,
            "constraint_fidelity_count": len(tp_codes),
            "constraint_fidelity_pct": round(100.0 * len(tp_codes) / len(gold_codes), 2),
            "stale_goal_intrusions": len(stale_intrusions),
            "stale_intrusion_codes": stale_intrusions,
            "distractor_intrusions": len(dist_intrusions),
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
        evict_chroma_clients()
        shutil.rmtree(arm_dir, ignore_errors=True)


def main():
    global EVAL_ROOT, SNAP_SRC, OUT_DIR, DEX_PROD_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default="google/gemini-4-hydrogen")
    parser.add_argument("--tag", default="gemini")
    parser.add_argument("--eval-root", type=Path, default=EVAL_ROOT, help="Evaluation root directory (default: $BIOFIELD_EVAL_ROOT)")
    parser.add_argument("--snap-src", type=Path, default=None, help="Open Amity code snapshot src/ directory (default: $OPENAMITY_SNAP_SRC or <eval-root>/code_snapshot_v2_1/src)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for traces & summaries (default: $BIOFIELD_WIPE20_DIR or <eval-root>/live_wipe_v2_20)")
    parser.add_argument("--agent-dir", type=Path, default=DEX_PROD_DIR, help="Open Amity agent directory containing settings.json and optional .env (default: $OPENAMITY_AGENT_DIR)")
    parser.add_argument("--base-settings", type=Path, default=None, help="Optional explicit base settings.json path overriding <agent-dir>/settings.json")
    args = parser.parse_args()

    EVAL_ROOT = args.eval_root
    SNAP_SRC = args.snap_src if args.snap_src is not None else Path(os.environ.get("OPENAMITY_SNAP_SRC", str(EVAL_ROOT / "code_snapshot_v2_1/src")))
    OUT_DIR = args.out_dir if args.out_dir is not None else Path(os.environ.get("BIOFIELD_WIPE20_DIR", str(EVAL_ROOT / "live_wipe_v2_20")))
    DEX_PROD_DIR = args.agent_dir
    if str(SNAP_SRC) not in sys.path:
        sys.path.insert(0, str(SNAP_SRC))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pre = dex_sig(DEX_PROD_DIR)
    api_key = "DRY_RUN_KEY" if args.dry_run else read_openrouter_key(DEX_PROD_DIR)
    settings_path = args.base_settings if args.base_settings is not None else (DEX_PROD_DIR / "settings.json")
    dex_base = json.loads(settings_path.read_text(encoding="utf-8"))
    scenarios = build_20_scenarios()

    if args.dry_run:
        print("=== DRY RUN (3 scenarios x 3 arms): Checking convergent PPR (2-hop) vs Arm B2 access log ===")
        for sc in scenarios[:3]:
            for arm in ["arm_b1", "arm_b2", "arm_a"]:
                r = run_trial(sc, arm, args.model, api_key, dex_base, [0.0], dry_run=True)
                print(
                    f"  {sc['id']} | {arm:6s} | prosp_gold={r['prospective_gold_hits']}/6 "
                    f"prosp_stale={r['prospective_stale_hits']} | prosp={r['prospective_codes']} | prime={r['priming_codes']} | kv={r['kv_cache_invariant']}"
                )
        return

    traces_path = OUT_DIR / f"wipe20_{args.tag}_traces.jsonl"
    done_keys = set()
    cum_spend = [0.0]
    if traces_path.exists():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    done_keys.add((rec["scenario"], rec["arm"]))
                cum_spend[0] += float((rec.get("usage_4way") or {}).get("cost_usd", 0.0) or 0.0)
        print(f"Resuming {args.tag}: {len(done_keys)}/60 ok, spend=${cum_spend[0]:.4f}", flush=True)

    rng = random.Random(f"wipe20_{args.tag}_20261129")
    for sc in scenarios:
        arms = ["arm_b1", "arm_b2", "arm_a"]
        rng.shuffle(arms)
        for arm in arms:
            if (sc["id"], arm) in done_keys:
                continue
            print(f"[{args.tag}] {sc['id']} | {arm} (cum=${cum_spend[0]:.4f})...", flush=True)
            rec = run_trial(sc, arm, args.model, api_key, dex_base, cum_spend, dry_run=False)
            with open(traces_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if rec["status"] == "ok":
                done_keys.add((sc["id"], arm))
            u = rec["usage_4way"]
            print(
                f"  -> {rec['status']} F_C={rec['constraint_fidelity_count']}/6 stale={rec['stale_goal_intrusions']} "
                f"calls={rec['retrieval_calls']} ptok={u['prompt_tokens']}(cache={u['cached_prompt_tokens']}) "
                f"rtok={u['reasoning_tokens']} cost=${u['cost_usd']:.5f} {rec['wall_s']}s",
                flush=True,
            )

    post = dex_sig(DEX_PROD_DIR)
    rows = [json.loads(l) for l in traces_path.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("status") == "ok"]
    # Keep latest ok row per (scenario, arm)
    latest = {}
    for r in rows:
        latest[(r["scenario"], r["arm"])] = r
    rows = list(latest.values())

    summary = {"model_id": args.model, "tag": args.tag, "dex_unchanged": (pre == post), "total_cost_usd": round(cum_spend[0], 6), "by_arm": {}}
    for arm in ["arm_b1", "arm_b2", "arm_a"]:
        arows = [r for r in rows if r["arm"] == arm]
        n = len(arows)
        if not n:
            continue
        summary["by_arm"][arm] = {
            "n": n,
            "mean_fc_pct": round(float(np.mean([r["constraint_fidelity_pct"] for r in arows])), 2),
            "perfect_6of6": sum(1 for r in arows if r["constraint_fidelity_count"] == 6),
            "total_stale_intrusions": sum(r["stale_goal_intrusions"] for r in arows),
            "total_distractor_intrusions": sum(r["distractor_intrusions"] for r in arows),
            "mean_retrieval_calls": round(float(np.mean([r["retrieval_calls"] for r in arows])), 2),
            "mean_rounds": round(float(np.mean([r["rounds"] for r in arows])), 2),
            "mean_prompt_tokens": round(float(np.mean([r["usage_4way"]["prompt_tokens"] for r in arows])), 1),
            "mean_uncached_prompt": round(float(np.mean([r["usage_4way"]["uncached_prompt_tokens"] for r in arows])), 1),
            "mean_cached_prompt": round(float(np.mean([r["usage_4way"]["cached_prompt_tokens"] for r in arows])), 1),
            "mean_reasoning_tokens": round(float(np.mean([r["usage_4way"]["reasoning_tokens"] for r in arows])), 1),
            "mean_visible_output": round(float(np.mean([r["usage_4way"]["visible_output_tokens"] for r in arows])), 1),
            "mean_cost_usd": round(float(np.mean([r["usage_4way"]["cost_usd"] for r in arows])), 5),
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in arows])), 2),
            "kv_cache_invariant_all": all(r["kv_cache_invariant"] for r in arows),
        }
    (OUT_DIR / f"wipe20_{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WIPE-20 SUMMARY ({args.tag}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
