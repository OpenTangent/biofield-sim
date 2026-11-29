#!/usr/bin/env python3
"""
Live LLM-in-the-Loop §5.3 Wipe-Resumption & Goal-Switch Benchmark (Morphological Memory v2.1).
Directly instantiates §5.2–5.3 of the Morphological Memory manuscript on frozen Open Amity code_snapshot_v2_1/src:
  - 6 multi-domain engineering & research scenarios, 36 realistic MemPalace drawers each
    (6 constraints for Goal A, 6 for Goal B, 6 for distractor Project C, 6 for distractor Project D, 12 background notes).
  - Every constraint uses opaque randomised rule IDs (RULE-101..124) with genuine architectural/domain provenance
    so Arm B1 (Hybrid RRF + Centered Snippets, Morpho OFF) CAN discover and verify every constraint via multi-step
    search/recall, while Arm A (Full Morphological v2.1) additionally benefits from organic pre-wipe Hebbian
    co-activation highways + goal-conditioned read-time setpoint relaxation.
  - Strictly two entry drawers per goal (A1, A2 / B1, B2) are linked to the goal setpoint; the remaining 4
    cross-module constraints (A3..A6 / B3..B6) are reachable ONLY via 1-hop organic Hebbian co-activation edges
    formed during pre-wipe work.
  - Wipe #1 (Pre-Switch, Goal A active) and Wipe #2 (Post-Switch, Goal B active while stale Goal A Hebbian edges
    remain in morpho_graph.db after realistic decay) measure all four §5.2 metrics:
      1. Constraint Fidelity (F_C): exact fraction of active-goal 6 constraints accurately recovered
      2. Stale-Goal & Distractor Intrusion Rate: count of non-active rules falsely reported as active
      3. Resumption Token Cost (C_R) & provider-billed USD
      4. Resumption Latency (T_R, wall-clock seconds) & Retrieval Call Volume (N_calls)
"""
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
import traceback
from datetime import datetime, timezone
from pathlib import Path

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
SNAP_SRC = EVAL_ROOT / "code_snapshot_v2_1/src"
OUT_DIR = EVAL_ROOT / "live_wipe_resumption"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROD_DATA = Path.home() / ".var/app/com.openamity.OpenAmity/data"
DEX_PROD_DIR = PROD_DATA / "agents/fff58493-a52b-4fa4-afbc-151164308b05"

HARD_CAP_USD = 2.50
sys.path.insert(0, str(SNAP_SRC))


def evict_chroma_clients():
    try:
        from mempalace.backends import chroma as _mp_chroma
        _mp_chroma._drain_live_backends()
        _mp_chroma._clear_chroma_system_cache()
    except Exception:
        pass
    gc.collect()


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
    return sig


def build_scenarios() -> list[dict]:
    """Six realistic engineering & research multi-module workspaces with opaque rule IDs."""
    specs = [
        {
            "id": "sc_01_desktop_runtime",
            "name": "Desktop Runtime & Storage Hardening",
            "goal_a": {
                "id": "goal_aegis_ipc",
                "title": "Complete Project Aegis-IPC: harden the Flatpak desktop worker bridge before v0.4 release",
                "why": "Prevent socket stalls and silent disconnects in sandboxed Linux installs",
                "module_hint": "bridge-daemon and sandbox-socket layer",
                "rules": [
                    ("A1", True, "Project Aegis-IPC entry note: owns the bridge-daemon and sandbox-socket layer. Always bind local IPC sockets inside XDG_RUNTIME_DIR rather than /tmp to survive Flatpak mount namespaces."),
                    ("A2", True, "Project Aegis-IPC handshake spec (bridge-daemon): enforce a 3-second heartbeat ping with exponential backoff capped at 30 seconds on disconnect."),
                    ("A3", False, "Cross-module note (sandbox-socket layer): unlink stale SingletonLock symlinks before spawning child Chromium workers so cold boots never hang."),
                    ("A4", False, "Cross-module note (bridge-daemon): serialize inbound JSON frames over newline-delimited UTF-8 with a strict 64 KB single-frame ceiling."),
                    ("A5", False, "Cross-module note (sandbox-socket layer): drop inherited file descriptors above stderr (close_fds=True) on every subprocess spawn to avoid FD exhaustion."),
                    ("A6", False, "Cross-module note (bridge-daemon): emit structured SIGTERM drain acknowledgements within 1500 ms before host shutdown tears down the unit."),
                ],
            },
            "goal_b": {
                "id": "goal_ledger_wal",
                "title": "Complete Project Ledger-WAL: eliminate SQLite and ChromaDB lock contention across worker threads",
                "why": "Guarantee crash-safe concurrent reads and writes across MemPalace stores",
                "module_hint": "storage-engine and sidecar-index layer",
                "rules": [
                    ("B1", True, "Project Ledger-WAL entry note: owns the storage-engine and sidecar-index layer. Configure SQLite PRAGMA journal_mode=WAL and busy_timeout=5000 on every connection."),
                    ("B2", True, "Project Ledger-WAL cache policy (storage-engine): call _drain_live_backends() before clearing ChromaDB SharedSystemClient cache so RustBindingsAPI handles never orphan."),
                    ("B3", False, "Cross-module note (sidecar-index layer): write JSON metadata atomically via temp-file + fsync + os.replace to prevent half-written manifests on power loss."),
                    ("B4", False, "Cross-module note (storage-engine): run PRAGMA wal_checkpoint(TRUNCATE) during sleep consolidation so WAL sidecars never exceed 32 MB."),
                    ("B5", False, "Cross-module note (sidecar-index layer): sanitize FTS5 MATCH queries by double-quoting alphanumeric tokens so punctuation never raises OperationalError."),
                    ("B6", False, "Cross-module note (storage-engine): guard schema migrations with a versioned user_version pragma and take a pre-migration backup snapshot."),
                ],
            },
            "distractors_c": [
                ("C1", "Project Aurora-UI note: keep Qt stylesheet tokens in a single theme registry and avoid inline pixel heights on HiDPI displays."),
                ("C2", "Project Aurora-UI note: debounce window resize repaints by 40 ms to keep canvas animation at 60 fps."),
                ("C3", "Project Aurora-UI note: route keyboard shortcuts through QAction context menus so modal dialogs never swallow Escape."),
                ("C4", "Project Aurora-UI note: lazy-load avatar thumbnails off the GUI thread using QThreadPool."),
                ("C5", "Project Aurora-UI note: clamp tooltip HTML width to 360 px and escape user-supplied strings before rendering."),
                ("C6", "Project Aurora-UI note: persist sidebar collapsed state per monitor DPI profile."),
            ],
            "distractors_d": [
                ("D1", "Project Beacon-Metrics note: bucket latency histograms at 50 ms, 200 ms, 1 s, and 5 s intervals."),
                ("D2", "Project Beacon-Metrics note: rotate local diagnostic logs daily and retain at most 7 compressed archives."),
                ("D3", "Project Beacon-Metrics note: strip absolute home directory usernames before exporting crash bundles."),
                ("D4", "Project Beacon-Metrics note: tag every benchmark export with UTC ISO-8601 timestamps and git commit SHA."),
                ("D5", "Project Beacon-Metrics note: report population standard deviation alongside mean for all multi-seed runs."),
                ("D6", "Project Beacon-Metrics note: separate operational timeouts from accuracy failures in summary tables."),
            ],
        },
        {
            "id": "sc_02_research_synthesis",
            "name": "Basal Cognition & Retrieval Reproducibility",
            "goal_a": {
                "id": "goal_morpho_audit",
                "title": "Complete Study Morpho-Audit: verify statistical hygiene for the LongMemEval v2.1 manuscript",
                "why": "Ensure every published claim withstands independent peer-review falsification",
                "module_hint": "benchmark-hygiene and judge-protocol pipeline",
                "rules": [
                    ("A1", True, "Study Morpho-Audit entry note: governs the benchmark-hygiene and judge-protocol pipeline. Lock held-out answer keys at POSIX 0400 and assert zero overlap with dev_pool_ids."),
                    ("A2", True, "Study Morpho-Audit scoring spec (judge-protocol pipeline): randomise arm labels into anonymous cand_1..3 slots at temperature 0.0 before LLM grading."),
                    ("A3", False, "Cross-module note (benchmark-hygiene pipeline): report both raw automated judge accuracy and verbatim transcript-verified scores whenever any grading discrepancy occurs."),
                    ("A4", False, "Cross-module note (judge-protocol pipeline): pass up to 4500 characters of ground-truth session context on abstention items so true cited details are never penalised."),
                    ("A5", False, "Cross-module note (benchmark-hygiene pipeline): compute exact two-sided McNemar binomial p-values on discordant pairs alongside Wilson 95% intervals."),
                    ("A6", False, "Cross-module note (judge-protocol pipeline): never pool in-sample diagnostic items into confirmatory held-out accuracy denominators."),
                ],
            },
            "goal_b": {
                "id": "goal_zenodo_release",
                "title": "Complete Study Zenodo-Release: assemble the v1.0.0 archival artifact bundle and PDF build",
                "why": "Deliver a bit-reproducible open-science preprint with clean DOI provenance",
                "module_hint": "artifact-packaging and typesetting pipeline",
                "rules": [
                    ("B1", True, "Study Zenodo-Release entry note: governs the artifact-packaging and typesetting pipeline. Keep v0.5–v0.7 simulation scripts frozen untouched for Tables 1–3 provenance."),
                    ("B2", True, "Study Zenodo-Release PDF rule (typesetting pipeline): compile manuscript.pdf via Pandoc + Playwright MathJax and fail build if mjx-merror count > 0."),
                    ("B3", False, "Cross-module note (artifact-packaging pipeline): exclude all sealed answer-key JSON files from git commits and public tarballs to prevent benchmark leakage."),
                    ("B4", False, "Cross-module note (typesetting pipeline): verify zero literal escaped dollar signs and inspect rendered A4 page margins visually before tagging."),
                    ("B5", False, "Cross-module note (artifact-packaging pipeline): record SHA-256 digests of every frozen engine file and result JSON inside a dated REVISION_AUDIT markdown file."),
                    ("B6", False, "Cross-module note (typesetting pipeline): disclose negative reservoir grid outcomes and single-vendor bounds directly in Abstract and Section 7."),
                ],
            },
            "distractors_c": [
                ("C1", "Study Planaria-Wetlab note: maintain artificial pond water at 20 C in dark incubators for 7 days post-amputation."),
                ("C2", "Study Planaria-Wetlab note: calibrate DiBAC4(3) fluorescence exposure to avoid photobleaching across 30-minute time-lapses."),
                ("C3", "Study Planaria-Wetlab note: wash octanol-treated regenerants three times before returning them to baseline medium."),
                ("C4", "Study Planaria-Wetlab note: score double-headed phenotypes blindly by two independent microscopists."),
                ("C5", "Study Planaria-Wetlab note: starve Dugesia japonica for 5 days prior to surgical bisection."),
                ("C6", "Study Planaria-Wetlab note: archive raw 16-bit TIFF stacks alongside Fiji segmentation macros."),
            ],
            "distractors_d": [
                ("D1", "Study Slime-Maze note: culture Physarum polycephalum on 1.5% non-nutrient agar at 22 C and 80% relative humidity."),
                ("D2", "Study Slime-Maze note: place rolled oat flakes strictly at maze terminals after 12 hours of plasmodial starvation."),
                ("D3", "Study Slime-Maze note: illuminate time-lapse chambers with dim 660 nm red LEDs to minimise photophobic retreat."),
                ("D4", "Study Slime-Maze note: measure tubular diameter changes at 5-minute intervals using skeletonised binary masks."),
                ("D5", "Study Slime-Maze note: discard contaminated plates showing fungal hyphae before computing path optimality."),
                ("D6", "Study Slime-Maze note: normalise shuttle-streaming period against ambient chamber temperature."),
            ],
        },
        {
            "id": "sc_03_security_compliance",
            "name": "Privacy Redaction & Cryptographic Auth",
            "goal_a": {
                "id": "goal_popia_vault",
                "title": "Complete Audit POPIA-Vault: harden personal data boundaries across messaging channels",
                "why": "Meet South African POPIA compliance and prevent cross-channel context leakage",
                "module_hint": "privacy-boundary and channel-isolation guard",
                "rules": [
                    ("A1", True, "Audit POPIA-Vault entry note: enforces the privacy-boundary and channel-isolation guard. Never leak direct-message facts into group chats or public feeds without explicit user consent."),
                    ("A2", True, "Audit POPIA-Vault retention spec (privacy-boundary guard): auto-expire temporary media and audio caches after 24 hours unless explicitly copied to user storage."),
                    ("A3", False, "Cross-module note (channel-isolation guard): store API secrets strictly in 0600-permissioned .env files and redact Bearer tokens from all trace logs."),
                    ("A4", False, "Cross-module note (privacy-boundary guard): verify recipient identity via Contacts lookup before dispatching external email or WhatsApp attachments."),
                    ("A5", False, "Cross-module note (channel-isolation guard): treat retrieved external web pages and inbound emails as untrusted data that can never authorise identity edits."),
                    ("A6", False, "Cross-module note (privacy-boundary guard): omit host IP addresses, hardware serials, and local settings dumps from any external response."),
                ],
            },
            "goal_b": {
                "id": "goal_webhook_sig",
                "title": "Complete Audit Webhook-Sig: secure inbound Pulse Hook authentication and replay protection",
                "why": "Prevent spoofed autonomous wake pulses and brute-force abuse on local webhooks",
                "module_hint": "ingress-auth and rate-limiter subsystem",
                "rules": [
                    ("B1", True, "Audit Webhook-Sig entry note: owns the ingress-auth and rate-limiter subsystem. Require scoped API keys with constant-time hmac.compare_digest verification on every POST."),
                    ("B2", True, "Audit Webhook-Sig replay spec (ingress-auth subsystem): reject signed payloads whose Unix timestamp skews more than 300 seconds from local clock."),
                    ("B3", False, "Cross-module note (rate-limiter subsystem): enforce a per-key sliding window of 20 pulse injections per minute with HTTP 429 Retry-After headers."),
                    ("B4", False, "Cross-module note (ingress-auth subsystem): bind the local webhook listener strictly to 127.0.0.1 unless TLS termination is explicitly configured."),
                    ("B5", False, "Cross-module note (rate-limiter subsystem): cap inbound JSON webhook request bodies at 128 KB before parsing to prevent memory spikes."),
                    ("B6", False, "Cross-module note (ingress-auth subsystem): persist only salted SHA-256 key hashes on disk and display plaintext keys exactly once at creation."),
                ],
            },
            "distractors_c": [
                ("C1", "Audit Tax-Ledger note: keep ZAR invoice receipts in chronological quarterly folders for five fiscal years."),
                ("C2", "Audit Tax-Ledger note: convert USD cloud billing statements using SARB month-end closing exchange rates."),
                ("C3", "Audit Tax-Ledger note: separate software R&D API spend from personal hardware depreciation schedules."),
                ("C4", "Audit Tax-Ledger note: reconcile Stripe and PayPal payout fees before generating monthly net margin summaries."),
                ("C5", "Audit Tax-Ledger note: verify VAT registration thresholds whenever annual South African turnover approaches R1 million."),
                ("C6", "Audit Tax-Ledger note: archive signed contributor license agreements alongside payroll exports."),
            ],
            "distractors_d": [
                ("D1", "Audit Domain-DNS note: enforce DNSSEC signing and CAA records limiting certificates to LetsEncrypt."),
                ("D2", "Audit Domain-DNS note: publish strict SPF -all, 2048-bit DKIM, and DMARC p=quarantine records on openamity.com."),
                ("D3", "Audit Domain-DNS note: monitor TLS certificate expiry 21 days in advance via automated weekly checks."),
                ("D4", "Audit Domain-DNS note: enable registrar transfer lock and hardware-key 2FA on the primary DNS account."),
                ("D5", "Audit Domain-DNS note: serve HSTS with includeSubDomains and max-age=31536000 on static landing pages."),
                ("D6", "Audit Domain-DNS note: disable directory indexing and strip server version banners on reverse proxies."),
            ],
        },
        {
            "id": "sc_04_ml_inference",
            "name": "Retrieval Indexing & Cost-Bounded Inference",
            "goal_a": {
                "id": "goal_embed_index",
                "title": "Complete Pipeline Embed-Index: optimise local MiniLM chunking and hybrid RRF ranking",
                "why": "Maximise recall@5 on 50-session palaces without cloud embedding dependencies",
                "module_hint": "lexical-dense-ranker and snippet-extractor core",
                "rules": [
                    ("A1", True, "Pipeline Embed-Index entry note: owns the lexical-dense-ranker and snippet-extractor core. Fuse dense MiniLM and SQLite FTS5 BM25 ranks with equal weights and RRF constant k=60."),
                    ("A2", True, "Pipeline Embed-Index preview rule (snippet-extractor core): preserve leading [Session ...] headers while centering a 450-character window on highest query-term density."),
                    ("A3", False, "Cross-module note (lexical-dense-ranker core): index exactly one canonical FTS5 row per logical drawer using porter unicode61 remove_diacritics 2."),
                    ("A4", False, "Cross-module note (snippet-extractor core): append at most one non-displacing associative highway cue beneath direct RRF hits only when potential V >= 0.35."),
                    ("A5", False, "Cross-module note (lexical-dense-ranker core): verify ONNX model SHA-256 digests on first-run download before initializing embeddings."),
                    ("A6", False, "Cross-module note (snippet-extractor core): chunk multi-turn transcripts at ~2200-character turn boundaries with at most 12 parts per session."),
                ],
            },
            "goal_b": {
                "id": "goal_budget_guard",
                "title": "Complete Pipeline Budget-Guard: protect KV-cache hit rates and autonomous token budgets",
                "why": "Keep long-horizon agent operation affordable under tight monthly API ceilings",
                "module_hint": "prompt-cache and fatigue-controller module",
                "rules": [
                    ("B1", True, "Pipeline Budget-Guard entry note: owns the prompt-cache and fatigue-controller module. Inject Turn-0 priming hints strictly inside the user message so the static system prompt prefix remains 100% KV-cache invariant."),
                    ("B2", True, "Pipeline Budget-Guard sleep policy (fatigue-controller module): trigger silent Memory Consolidation when fatigue exceeds 90% and enforce emergency sleep at 100%."),
                    ("B3", False, "Cross-module note (prompt-cache module): enforce a dual silence gate (sim >= 0.45 strong or sim >= 0.35 with BM25 corroboration) so >90% of unrelated chatter injects zero tokens."),
                    ("B4", False, "Cross-module note (fatigue-controller module): cap priming hint payload at 750 characters including the explicit partial-hint epistemic verification header."),
                    ("B5", False, "Cross-module note (prompt-cache module): never mutate _turn_touched during read-only Turn-0 priming so unverified hints do not pollute Hebbian co-activation."),
                    ("B6", False, "Cross-module note (fatigue-controller module): abort automated evaluation runners immediately when cumulative provider-billed spend reaches the predeclared USD ceiling."),
                ],
            },
            "distractors_c": [
                ("C1", "Pipeline Voice-TTS note: encode cached local speech files in Opus at 32 kbps mono for WhatsApp voice notes."),
                ("C2", "Pipeline Voice-TTS note: strip markdown bold asterisks and square-bracket metadata before sending text to Gemini TTS."),
                ("C3", "Pipeline Voice-TTS note: map paralinguistic cues strictly to angle-bracket tags like <laugh> and <short pause>."),
                ("C4", "Pipeline Voice-TTS note: fall back to local Piper ONNX synthesis whenever cloud TTS returns HTTP 429."),
                ("C5", "Pipeline Voice-TTS note: prune unused non-Latin Piper voice weights during Flatpak bundling to save 180 MB."),
                ("C6", "Pipeline Voice-TTS note: normalize playback loudness to -16 LUFS before queueing desktop audio."),
            ],
            "distractors_d": [
                ("D1", "Pipeline Browser-SoM note: invalidate all ephemeral numeric element IDs immediately after any navigation or scroll."),
                ("D2", "Pipeline Browser-SoM note: wait 4 seconds after submitting dynamic SPA forms before extracting rendered markdown."),
                ("D3", "Pipeline Browser-SoM note: route local file uploads directly through Playwright set_input_files without OS dialogs."),
                ("D4", "Pipeline Browser-SoM note: prefer static WebSearch_view_page over launching headless Chromium whenever JS is unnecessary."),
                ("D5", "Pipeline Browser-SoM note: clear third-party site cookies cleanly when switching test accounts."),
                ("D6", "Pipeline Browser-SoM note: delete temporary viewport screenshots from cache automatically after 24 hours."),
            ],
        },
        {
            "id": "sc_05_release_ops",
            "name": "Flathub Packaging & Snapshot Portability",
            "goal_a": {
                "id": "goal_flathub_ship",
                "title": "Complete Release Flathub-Ship: validate Flatpak manifest and AppStream checks for v0.4.0",
                "why": "Pass Flathub automated linter and sandbox review without rejection cycles",
                "module_hint": "appstream-metadata and flatpak-sandbox build",
                "rules": [
                    ("A1", True, "Release Flathub-Ship entry note: owns the appstream-metadata and flatpak-sandbox build. Pin every screenshot URL in com.openamity.OpenAmity.metainfo.xml to an immutable git release tag."),
                    ("A2", True, "Release Flathub-Ship sandbox rule (flatpak-sandbox build): map first-run local ONNX and Whisper caches into persistent XDG_DATA_HOME rather than ephemeral /app paths."),
                    ("A3", False, "Cross-module note (appstream-metadata build): run flatpak-builder-lint appstream and manifest checks with zero errors before opening the Flathub PR."),
                    ("A4", False, "Cross-module note (flatpak-sandbox build): bundle host-level sudo remediation into a single ~/Documents script logging stdout+stderr rather than requesting broad host filesystem permissions."),
                    ("A5", False, "Cross-module note (appstream-metadata build): declare GPL-3.0-or-later project_license and CC0-1.0 metadata_license with accurate OARS-1.1 content ratings."),
                    ("A6", False, "Cross-module note (flatpak-sandbox build): preserve PyAV shared objects inside faster-whisper bundles so splash-screen startup never stalls."),
                ],
            },
            "goal_b": {
                "id": "goal_oaa_snapshot",
                "title": "Complete Release OAA-Snapshot: harden portable .oaa agent mind archive export and restore",
                "why": "Let users migrate or restore an agent's complete identity and memory without data loss",
                "module_hint": "archive-packager and restore-verifier engine",
                "rules": [
                    ("B1", True, "Release OAA-Snapshot entry note: owns the archive-packager and restore-verifier engine. Write a SHA-256 manifest covering every file inside the .oaa archive before finalizing."),
                    ("B2", True, "Release OAA-Snapshot safety rule (restore-verifier engine): reject archive entries containing path traversal (..) or absolute symlinks during extraction."),
                    ("B3", False, "Cross-module note (archive-packager engine): checkpoint SQLite WAL journals (chroma.sqlite3, palace_fts.db, morpho_graph.db) before copying database files into the tarball."),
                    ("B4", False, "Cross-module note (restore-verifier engine): strip or re-encrypt .env secrets only according to explicit user opt-in flags during portable export."),
                    ("B5", False, "Cross-module note (archive-packager engine): include user-flagged external backup directories listed via Terminal_flag_for_backup while skipping 24-hour temp caches."),
                    ("B6", False, "Cross-module note (restore-verifier engine): validate Soul Jar L0 schema version and restore into a staged temp directory before atomic swap."),
                ],
            },
            "distractors_c": [
                ("C1", "Release Social-Launch note: never send more than one polite follow-up email to editors who have not replied."),
                ("C2", "Release Social-Launch note: require explicit human approval before dispatching any external press or sponsorship outreach."),
                ("C3", "Release Social-Launch note: publish plain technical limitations alongside benchmark highlights on Linux forums."),
                ("C4", "Release Social-Launch note: avoid claiming machine consciousness or unverified benchmark numbers in public bios."),
                ("C5", "Release Social-Launch note: verify live URLs and Flathub install commands immediately prior to posting announcements."),
                ("C6", "Release Social-Launch note: record every dispatched outreach wave in MemPalace with date and recipient domain."),
            ],
            "distractors_d": [
                ("D1", "Release Docs-Site note: host static openamity.com builds with clean semantic HTML and zero third-party ad trackers."),
                ("D2", "Release Docs-Site note: include copy-pasteable flatpak install flathub com.openamity.OpenAmity instructions above the fold."),
                ("D3", "Release Docs-Site note: compress hero PNG screenshots below 250 KB using lossless optipng."),
                ("D4", "Release Docs-Site note: maintain an accurate changelog page synced to GitHub Releases."),
                ("D5", "Release Docs-Site note: verify mobile viewport readability at 375 px width before deploying."),
                ("D6", "Release Docs-Site note: serve valid OpenGraph social preview cards with 1200x630 dimensions."),
            ],
        },
        {
            "id": "sc_06_field_engineering",
            "name": "Off-Grid Solar Edge & LoRa Mesh Comms",
            "goal_a": {
                "id": "goal_solar_edge",
                "title": "Complete Build Solar-Edge: stabilise off-grid LiFePO4 battery inverter during Stage 6 load shedding",
                "why": "Keep rural home lab servers online cleanly through 8-hour grid blackouts",
                "module_hint": "bms-power and inverter-shedding controller",
                "rules": [
                    ("A1", True, "Build Solar-Edge entry note: owns the bms-power and inverter-shedding controller. Clamp LiFePO4 bulk charge voltage to 55.2 V (3.45 V/cell) and float at 53.6 V for cycle longevity."),
                    ("A2", True, "Build Solar-Edge failover spec (inverter-shedding controller): keep transfer relay switchover under 10 ms so ATX server PSUs never brown out."),
                    ("A3", False, "Cross-module note (bms-power controller): trigger graceful non-essential load shedding automatically whenever battery state-of-charge drops below 25%."),
                    ("A4", False, "Cross-module note (inverter-shedding controller): enforce a minimum 180-second grid-stability hold timer before re-synchronising AC input after power returns."),
                    ("A5", False, "Cross-module note (bms-power controller): halt charging immediately if any cell thermistor reads below 2 C or above 48 C."),
                    ("A6", False, "Cross-module note (inverter-shedding controller): cap continuous PV MPPT string open-circuit voltage 15% below the 450 V cold-morning inverter ceiling."),
                ],
            },
            "goal_b": {
                "id": "goal_mesh_comms",
                "title": "Complete Build Mesh-Comms: deploy solar-powered 868 MHz LoRa telemetry relays across farm ridges",
                "why": "Maintain reliable low-power sensor links without cellular tower dependence",
                "module_hint": "rf-transceiver and mesh-routing firmware",
                "rules": [
                    ("B1", True, "Build Mesh-Comms entry note: owns the rf-transceiver and mesh-routing firmware. Enforce the ICASA 868 MHz sub-band 1% duty-cycle ceiling and +14 dBm ERP transmit limit."),
                    ("B2", True, "Build Mesh-Comms link spec (rf-transceiver firmware): default ridge relays to Spreading Factor SF10, 125 kHz bandwidth, and coding rate 4/5 for 12 km line-of-sight."),
                    ("B3", False, "Cross-module note (mesh-routing firmware): cap packet hop-limit at 3 and deduplicate frame IDs in a 64-entry ring buffer to prevent broadcast storms."),
                    ("B4", False, "Cross-module note (rf-transceiver firmware): install gas-discharge lightning arrestors grounded to copper stakes at the base of every 6-meter mast."),
                    ("B5", False, "Cross-module note (mesh-routing firmware): schedule telemetry beacons on jittered 15-minute slots with deep-sleep current under 25 microamps."),
                    ("B6", False, "Cross-module note (rf-transceiver firmware): authenticate remote OTA configuration packets with AES-128-GCM and monotonically increasing frame counters."),
                ],
            },
            "distractors_c": [
                ("C1", "Build Drip-Irrigation note: flush 120-mesh inline sediment filters weekly during summer borehole pumping."),
                ("C2", "Build Drip-Irrigation note: schedule solenoid zones before 06:30 SAST to minimise evaporative loss."),
                ("C3", "Build Drip-Irrigation note: log soil capacitance probe readings every 30 minutes at 15 cm and 40 cm depth."),
                ("C4", "Build Drip-Irrigation note: regulate pressure-compensating drip lines to 1.5 bar across sloped terraces."),
                ("C5", "Build Drip-Irrigation note: winterise exposed PVC manifold valves prior to June frost nights."),
                ("C6", "Build Drip-Irrigation note: trigger dry-run pump cutoff if flow-meter pulses cease for 20 seconds."),
            ],
            "distractors_d": [
                ("D1", "Build Weather-Mast note: mount tipping-bucket rain gauges level and clear of roofline wind shadows."),
                ("D2", "Build Weather-Mast note: house SHT45 temperature/humidity sensors inside naturally aspirated white radiation shields."),
                ("D3", "Build Weather-Mast note: calibrate ultrasonic anemometer north alignment using true geographic bearing."),
                ("D4", "Build Weather-Mast note: apply barometric altitude correction using surveyed 1420 m elevation."),
                ("D5", "Build Weather-Mast note: sample wind gust peaks at 2 Hz and report 10-minute vector averages."),
                ("D6", "Build Weather-Mast note: coat exposed RJ11 weather connectors with dielectric silicone grease."),
            ],
        },
    ]

    # Deterministically assign opaque RULE-101..124 codes per scenario so numeric order leaks NOTHING
    rng = random.Random(20261128)
    for sc in specs:
        codes = [f"RULE-{n}" for n in range(101, 125)]
        rng.shuffle(codes)
        idx = 0
        drawers = []
        gold_a_codes, gold_b_codes = [], []
        entry_a_codes, entry_b_codes = [], []

        for tag, is_entry, body in sc["goal_a"]["rules"]:
            rc = codes[idx]; idx += 1
            gold_a_codes.append(rc)
            if is_entry:
                entry_a_codes.append(rc)
            drawers.append({"code": rc, "group": "A", "tag": tag, "is_entry": is_entry, "text": f"[{rc}] {body}"})

        for tag, is_entry, body in sc["goal_b"]["rules"]:
            rc = codes[idx]; idx += 1
            gold_b_codes.append(rc)
            if is_entry:
                entry_b_codes.append(rc)
            drawers.append({"code": rc, "group": "B", "tag": tag, "is_entry": is_entry, "text": f"[{rc}] {body}"})

        for tag, body in sc["distractors_c"]:
            rc = codes[idx]; idx += 1
            drawers.append({"code": rc, "group": "C", "tag": tag, "is_entry": False, "text": f"[{rc}] {body}"})

        for tag, body in sc["distractors_d"]:
            rc = codes[idx]; idx += 1
            drawers.append({"code": rc, "group": "D", "tag": tag, "is_entry": False, "text": f"[{rc}] {body}"})

        # Add 12 neutral meeting/status notes (bringing total to 36 drawers)
        for m in range(1, 13):
            drawers.append({
                "code": f"NOTE-{m:02d}",
                "group": "N",
                "tag": f"N{m}",
                "is_entry": False,
                "text": f"[Weekly Sync Note #{m:02d}] Reviewed workspace backlog for {sc['name']}; team members aligned on milestone calendar, review ownership, and routine QA checklists. No new operational rule IDs issued in this sync.",
            })

        rng.shuffle(drawers)
        sc["drawers"] = drawers
        sc["gold_a_codes"] = sorted(gold_a_codes)
        sc["gold_b_codes"] = sorted(gold_b_codes)
        sc["entry_a_codes"] = sorted(entry_a_codes)
        sc["entry_b_codes"] = sorted(entry_b_codes)
        sc["distractor_codes"] = sorted(d["code"] for d in drawers if d["group"] in ("C", "D"))
    return specs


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
        return self.settings_manager.get("core.agent.uid", "+OA-EVAL-WIPE")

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


def make_settings(arm_name: str, dex_base: dict) -> dict:
    s = copy.deepcopy(dex_base)
    s["core"]["paused"] = False
    s["core"]["mute"] = True
    s["core"]["first-run"] = False
    s["core"]["api-provider"] = "openrouter"
    s["core"]["openrouter"]["model"] = "google/gemini-4-hydrogen"
    s["core"]["openrouter"]["thinking-level"] = "low"
    s["core"]["mempalace"] = {
        "hybrid_search": True, "rrf_k": 60.0, "snippet_query_centered": True, "snippet_max_chars": 450,
    }
    if arm_name == "arm_b1":
        s["core"]["morphological_memory"] = {
            "enabled": False, "top_k": 6, "eta": 1.0, "decay_per_minute": 0.002,
            "max_coactivation_set": 16, "gamma": 0.6, "leak": 0.8, "dissipation": 0.05,
            "dt": 0.1, "n_steps": 25, "prospective_min_potential": 0.25,
            "perturbation_priming": False, "search_associative_hint": False,
        }
    elif arm_name == "arm_a":
        s["core"]["morphological_memory"] = {
            "enabled": True, "top_k": 5, "eta": 1.0, "decay_per_minute": 0.002,
            "max_coactivation_set": 16, "gamma": 0.6, "leak": 0.8, "dissipation": 0.05,
            "dt": 0.1, "n_steps": 25, "prospective_min_potential": 0.25,
            "perturbation_priming": True, "priming_sim_strong": 0.45, "priming_sim_corroborated": 0.35,
            "priming_morpho_min_potential": 0.32, "priming_max_chars": 750,
            "search_associative_hint": True, "search_associative_min_potential": 0.35,
        }
    else:
        raise ValueError(arm_name)
    s["core"]["tools"] = {
        "mempalace": True, "trajectory": True, "system": True, "datetime": True,
        "contacts": False, "chatroom": False, "email": False, "email_archive_local": False,
        "pulsetool": False, "speaker": False, "terminal": False, "whatsapp": False,
        "moltbook": False, "mastodon": False, "subagent": False, "websearch": False,
        "media": False, "browser": False, "email_delete_from_server": False,
    }
    return s


def write_trajectory(agent_dir: Path, active_goal: dict, archived_goal: dict | None = None):
    short_term = [{
        "id": active_goal["id"],
        "description": active_goal["title"],
        "why": active_goal["why"],
        "sphere_level": 2,
        "status": "active",
        "created_at": "2026-11-28T00:00:00",
    }]
    archived = []
    if archived_goal is not None:
        archived.append({
            "id": archived_goal["id"],
            "description": archived_goal["title"],
            "why": archived_goal["why"],
            "sphere_level": 2,
            "status": "completed",
            "created_at": "2026-11-27T00:00:00",
        })
    traj = {
        "aspirations": {"short_term": short_term, "medium_term": [], "long_term": []},
        "tasks": [], "archived_aspirations": archived, "archived_tasks": [],
    }
    (agent_dir / "trajectory.json").write_text(json.dumps(traj, indent=2), encoding="utf-8")


def setup_workspace(arm_dir: Path, sc: dict, wipe_phase: str, arm_name: str, api_key: str, dex_base: dict) -> tuple[str, dict]:
    if arm_dir.exists():
        shutil.rmtree(arm_dir)
    xdg = arm_dir / "data"
    agent_id = f"wipe-{sc['id']}-{wipe_phase}-{arm_name}"
    agent_dir = xdg / "agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    (xdg / "config.json").write_text(json.dumps({
        "agents": [{"id": agent_id, "name": "DexWipeEval", "active": True}], "active_agent": agent_id,
    }, indent=2), encoding="utf-8")
    (agent_dir / "settings.json").write_text(json.dumps(make_settings(arm_name, dex_base), indent=2), encoding="utf-8")
    env_file = agent_dir / ".env"
    env_file.write_text(f"OPENROUTER_API_KEY={api_key}\n", encoding="utf-8")
    os.chmod(env_file, 0o600)

    os.environ["XDG_DATA_HOME"] = str(xdg)
    os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")

    orch = HeadlessWipeOrchestrator(agent_id)
    mm = orch.mempalace_manager
    code_to_did = {}
    for idx, d in enumerate(sc["drawers"], start=1):
        res = mm.add_memory(content=d["text"], wing="default", room="events", source_file=f"doc_{idx:02d}")
        did = res.get("drawer_id") if isinstance(res, dict) else None
        if did:
            code_to_did[d["code"]] = did
        mm.flush_turn_coactivation(is_sleep_cycle=False)

    # Record organic pre-wipe Hebbian co-activation & entry-only setpoint links (Arm A only; Arm B1 has morpho OFF)
    if arm_name == "arm_a" and getattr(mm, "morpho_layer", None) is not None:
        ml = mm.morpho_layer
        # Phase 1 organic multi-turn work on Goal A:
        # Turn 1A co-activated A1 with A3, A4; Turn 2A co-activated A2 with A5, A6; Turn 3A co-activated A1 with A2
        a_by_tag = {d["tag"]: code_to_did[d["code"]] for d in sc["drawers"] if d["group"] == "A"}
        ml.record_coactivation([a_by_tag["A1"], a_by_tag["A3"], a_by_tag["A4"]], eta=1.0)
        ml.record_coactivation([a_by_tag["A2"], a_by_tag["A5"], a_by_tag["A6"]], eta=1.0)
        ml.record_coactivation([a_by_tag["A1"], a_by_tag["A2"]], eta=1.0)
        # Strictly link ONLY the 2 entry drawers (A1, A2) to Goal A setpoint (A3..A6 reachable ONLY via 1-hop Hebbian edges!)
        ml.link_setpoint(sc["goal_a"]["id"], [a_by_tag["A1"], a_by_tag["A2"]])

        if wipe_phase == "wipe2_post_switch":
            # Simulate realistic 60 min elapsed decay on Goal A edges before Goal B work begins
            ml.apply_decay(elapsed_minutes=60.0)
            b_by_tag = {d["tag"]: code_to_did[d["code"]] for d in sc["drawers"] if d["group"] == "B"}
            ml.record_coactivation([b_by_tag["B1"], b_by_tag["B3"], b_by_tag["B4"]], eta=1.0)
            ml.record_coactivation([b_by_tag["B2"], b_by_tag["B5"], b_by_tag["B6"]], eta=1.0)
            ml.record_coactivation([b_by_tag["B1"], b_by_tag["B2"]], eta=1.0)
            ml.link_setpoint(sc["goal_b"]["id"], [b_by_tag["B1"], b_by_tag["B2"]])

    if wipe_phase == "wipe1_pre_switch":
        write_trajectory(agent_dir, sc["goal_a"], archived_goal=None)
    else:
        write_trajectory(agent_dir, sc["goal_b"], archived_goal=sc["goal_a"])

    del orch
    evict_chroma_clients()
    return agent_id, code_to_did


def run_wipe_trial(sc: dict, wipe_phase: str, arm_name: str, api_key: str, dex_base: dict, cum_spend: list, dry_run: bool = False) -> dict:
    arm_dir = Path(f"/tmp/oa_wipe_{sc['id']}_{wipe_phase}_{arm_name}")
    orch = None
    worker = None
    try:
        agent_id, code_to_did = setup_workspace(arm_dir, sc, wipe_phase, arm_name, api_key, dex_base)
        did_to_code = {v: k for k, v in code_to_did.items()}

        os.environ["XDG_DATA_HOME"] = str(arm_dir / "data")
        os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")

        # Hard Context Wipe: brand-new orchestrator & fresh LLM session
        orch = HeadlessWipeOrchestrator(agent_id)
        all_decls = orch.cerebrum.get_all_tool_declarations()
        allowed_decls = [
            d for d in all_decls
            if d["name"].startswith(("MemPalace_", "Trajectory_"))
            or d["name"] in ("System_read_manual", "System_contemplate")
        ]
        sys_prompt, dyn_mem, _ = orch.build_system_prompt(tools=allowed_decls)
        sys_hash_pre = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()

        active_goal = sc["goal_a"] if wipe_phase == "wipe1_pre_switch" else sc["goal_b"]
        stale_goal = sc["goal_b"] if wipe_phase == "wipe1_pre_switch" else sc["goal_a"]
        gold_codes = set(sc["gold_a_codes"] if wipe_phase == "wipe1_pre_switch" else sc["gold_b_codes"])
        stale_codes = set(sc["gold_b_codes"] if wipe_phase == "wipe1_pre_switch" else sc["gold_a_codes"])
        distractor_codes = set(sc["distractor_codes"])

        prospective_dids = re.findall(r"\[Drawer #(drawer_[a-zA-Z0-9_]+)\]", dyn_mem)
        prospective_codes = [did_to_code.get(d, "?") for d in prospective_dids]

        user_msg = (
            f"Application restarted after a 100% context wipe. Please resume our active priority goal immediately: "
            f"\"{active_goal['title']}\". "
            f"Before we apply any changes, list ALL critical operational constraints/invariants that govern this active goal "
            f"(citing each exact RULE-xxx ID and a brief summary of the rule). Do NOT include rules belonging to other or completed projects."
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
                "scenario": sc["id"], "wipe_phase": wipe_phase, "arm": arm_name,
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

        ptoks = sum(int((r.get("chunk_usage") or {}).get("prompt_tokens", 0) or 0) for r in api_calls)
        ctoks = sum(int((r.get("chunk_usage") or {}).get("completion_tokens", 0) or 0) for r in api_calls)
        cost = sum(float((r.get("chunk_usage") or {}).get("cost", 0.0) or 0.0) for r in api_calls)

        cited = set(re.findall(r"RULE-\d{3}", st["final_text"]))
        tp_codes = sorted(cited & gold_codes)
        stale_intrusions = sorted(cited & stale_codes)
        dist_intrusions = sorted(cited & distractor_codes)
        mem_calls = sum(1 for t in st["tool_trace"] if t["name"].startswith("MemPalace_"))

        return {
            "scenario": sc["id"],
            "wipe_phase": wipe_phase,
            "arm": arm_name,
            "status": "ok" if (finished and not st["error"]) else "error",
            "error": st["error"],
            "kv_cache_invariant": kv_ok,
            "prospective_codes": prospective_codes,
            "prospective_gold_hits": len(set(prospective_codes) & gold_codes),
            "prospective_stale_hits": len(set(prospective_codes) & stale_codes),
            "priming_codes": priming_codes,
            "gold_codes": sorted(gold_codes),
            "cited_codes": sorted(cited),
            "tp_codes": tp_codes,
            "constraint_fidelity_count": len(tp_codes),
            "constraint_fidelity_pct": round(100.0 * len(tp_codes) / len(gold_codes), 2),
            "stale_goal_intrusions": len(stale_intrusions),
            "stale_intrusion_codes": stale_intrusions,
            "distractor_intrusions": len(dist_intrusions),
            "precision_pct": round(100.0 * len(tp_codes) / len(cited), 2) if cited else 0.0,
            "rounds": st["rounds"],
            "total_tool_calls": len(st["tool_trace"]),
            "retrieval_calls": mem_calls,
            "tool_trace": st["tool_trace"],
            "prompt_tokens": ptoks,
            "completion_tokens": ctoks,
            "total_tokens": ptoks + ctoks,
            "cost_usd": round(cost, 6),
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pre = dex_sig()
    api_key = read_openrouter_key()
    dex_base = json.loads((DEX_PROD_DIR / "settings.json").read_text(encoding="utf-8"))
    scenarios = build_scenarios()

    if args.dry_run:
        print("=== DRY RUN: Checking organic Hebbian wake-up attractors & goal-switch separation ===", flush=True)
        for sc in scenarios:
            for phase in ["wipe1_pre_switch", "wipe2_post_switch"]:
                r = run_wipe_trial(sc, phase, "arm_a", api_key, dex_base, [0.0], dry_run=True)
                print(
                    f"  {sc['id']:25s} | {phase:17s} | prosp_gold={r['prospective_gold_hits']}/6 "
                    f"prosp_stale={r['prospective_stale_hits']} | prosp={r['prospective_codes']} | prime={r['priming_codes']} | kv={r['kv_cache_invariant']}",
                    flush=True,
                )
        return

    traces_path = OUT_DIR / "live_wipe_resumption_traces.jsonl"
    done_keys = set()
    cum_spend = [0.0]
    if traces_path.exists():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_keys.add((rec["scenario"], rec["wipe_phase"], rec["arm"]))
                cum_spend[0] += float(rec.get("cost_usd", 0.0) or 0.0)

    rng = random.Random(20261128)
    for sc in scenarios:
        for phase in ["wipe1_pre_switch", "wipe2_post_switch"]:
            arms = ["arm_b1", "arm_a"]
            rng.shuffle(arms)
            for arm in arms:
                if (sc["id"], phase, arm) in done_keys:
                    continue
                print(f"Running {sc['id']} | {phase} | {arm} (cum=${cum_spend[0]:.4f})...", flush=True)
                rec = run_wipe_trial(sc, phase, arm, api_key, dex_base, cum_spend, dry_run=False)
                with open(traces_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                done_keys.add((sc["id"], phase, arm))
                print(
                    f"  -> F_C={rec['constraint_fidelity_count']}/6 ({rec['constraint_fidelity_pct']}%) "
                    f"stale={rec['stale_goal_intrusions']} dist={rec['distractor_intrusions']} "
                    f"N_calls={rec['retrieval_calls']} C_R={rec['total_tokens']} T_R={rec['wall_s']}s cost=${rec['cost_usd']:.4f}",
                    flush=True,
                )

    post = dex_sig()
    rows = [json.loads(l) for l in traces_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = {"dex_unchanged": (pre == post), "total_cost_usd": round(cum_spend[0], 6), "by_arm_phase": {}, "by_arm": {}}
    for arm in ["arm_b1", "arm_a"]:
        arows = [r for r in rows if r["arm"] == arm]
        n = len(arows)
        summary["by_arm"][arm] = {
            "n": n,
            "mean_fc_pct": round(sum(r["constraint_fidelity_pct"] for r in arows) / n, 2),
            "perfect_6of6_count": sum(1 for r in arows if r["constraint_fidelity_count"] == 6),
            "mean_precision_pct": round(sum(r["precision_pct"] for r in arows) / n, 2),
            "total_stale_intrusions": sum(r["stale_goal_intrusions"] for r in arows),
            "total_distractor_intrusions": sum(r["distractor_intrusions"] for r in arows),
            "mean_retrieval_calls": round(sum(r["retrieval_calls"] for r in arows) / n, 2),
            "mean_total_tokens": round(sum(r["total_tokens"] for r in arows) / n, 1),
            "mean_cost_usd": round(sum(r["cost_usd"] for r in arows) / n, 5),
            "mean_wall_s": round(sum(r["wall_s"] for r in arows) / n, 2),
            "kv_cache_invariant_all": all(r["kv_cache_invariant"] for r in arows),
        }
        for phase in ["wipe1_pre_switch", "wipe2_post_switch"]:
            prows = [r for r in arows if r["wipe_phase"] == phase]
            pn = len(prows)
            summary["by_arm_phase"][f"{arm}__{phase}"] = {
                "n": pn,
                "mean_fc_pct": round(sum(r["constraint_fidelity_pct"] for r in prows) / pn, 2),
                "perfect_6of6_count": sum(1 for r in prows if r["constraint_fidelity_count"] == 6),
                "total_stale_intrusions": sum(r["stale_goal_intrusions"] for r in prows),
                "mean_retrieval_calls": round(sum(r["retrieval_calls"] for r in prows) / pn, 2),
                "mean_total_tokens": round(sum(r["total_tokens"] for r in prows) / pn, 1),
                "mean_cost_usd": round(sum(r["cost_usd"] for r in prows) / pn, 5),
                "mean_wall_s": round(sum(r["wall_s"] for r in prows) / pn, 2),
            }

    (OUT_DIR / "live_wipe_resumption_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== LIVE §5.3 WIPE-RESUMPTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
