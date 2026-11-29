#!/usr/bin/env python3
"""Zero-cost ($0.00) live verification of frozen code_snapshot_v2 (WP1-WP5 + Slice 2 Silence Gate)."""
import json, os, shutil, sys, tempfile, time
from pathlib import Path

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
sys.path.insert(0, str(EVAL_ROOT / "code_snapshot_v2/src"))

UNRELATED = [
    "Morning!", "Thanks, that makes sense.", "Ok sounds good",
    "What is the capital of France?",
    "Can you write a quick Python function to merge two sorted lists?",
    "Explain the difference between TCP and UDP briefly.",
    "How do I invert a binary tree in Rust?",
    "What is the boiling point of water at 2,000 metres elevation?",
    "Convert 45 degrees Celsius to Fahrenheit.",
    "Who wrote Crime and Punishment?",
    "Explain how SQLite WAL mode works.",
    "What does HTTP status code 429 mean?",
    "Give me a bash one-liner to find the 10 largest files in a directory.",
    "How many planets are in the solar system?",
    "What is the time complexity of quicksort in the worst case?",
    "Draft a short git commit message for fixing a race condition.",
    "What is the difference between a mutex and a semaphore?",
    "Translate 'good afternoon' into Zulu and Afrikaans.",
    "How does RSA public-key encryption work conceptually?",
    "Write a regex to match ISO 8601 dates like 2026-11-21.",
    "What year did the Berlin Wall fall?",
    "Explain Bayes' theorem in two sentences.",
    "How do I rebase an interactive git branch safely?",
    "What is the chemical formula for ozone?",
    "Give me three synonyms for 'meticulous'.",
    "How does garbage collection differ between Go and Python?",
    "What is the speed of light in kilometres per second?",
    "Explain what a bloom filter is used for.",
    "How do I check disk usage on Linux using df and du?",
    "What is the Pythagorean theorem?",
]

t0 = time.monotonic()
td = Path(tempfile.mkdtemp(prefix="oa_v2_slice2_"))
try:
    os.environ["XDG_DATA_HOME"] = str(td / "data")
    os.environ["XDG_CACHE_HOME"] = str(Path.home() / ".cache")
    agent_id = "slice2-verify"
    agent_dir = td / "data/agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    default_settings = json.loads((EVAL_ROOT / "code_snapshot_v2/src/config/settings.default.json").read_text())
    (agent_dir / "settings.json").write_text(json.dumps(default_settings, indent=2))

    from core.mempalace_manager import MemPalaceManager
    mm = MemPalaceManager(agent_id=agent_id)

    print("WP3 _turn_touched after init:", list(mm._turn_touched), flush=True)
    assert len(mm._turn_touched) == 0, f"Sanctuary leak still present: {mm._turn_touched}"

    scrubbed = json.loads((EVAL_ROOT / "pilot_v039/pilot_12_scrubbed_inputs.json").read_text())
    item06 = [x for x in scrubbed if x["eval_item_id"] == "item_06"][0]
    for sess in item06["sessions"]:
        s_num, s_date = sess["session_num"], sess["date"]
        blocks, cur, cc = [], [], 0
        for t in sess["turns"]:
            line = f"{'User' if t['role']=='user' else 'Assistant'}: {t['content']}"
            if cur and cc + len(line) > 2200:
                blocks.append("\n\n".join(cur)); cur = [line]; cc = len(line)
            else:
                cur.append(line); cc += len(line)
        if cur: blocks.append("\n\n".join(cur))
        if len(blocks) > 12: blocks = blocks[:11] + ["\n\n".join(blocks[11:])]
        for pi, body in enumerate(blocks, 1):
            mm.add_memory(f"[Session {s_num:03d} | Date: {s_date} | Part {pi}/{len(blocks)}]\n{body}", wing="default", room="events", source_file=f"session_{s_num:03d}")
        mm.flush_turn_coactivation(is_sleep_cycle=False)

    print(f"Ingested in {time.monotonic()-t0:.1f}s | FTS count={mm.fts_index.count()}", flush=True)
    assert mm.fts_index.count() > 40

    bridge_res = mm.consolidate_semantic_bridges()
    print("WP4.3 consolidate_semantic_bridges:", bridge_res, flush=True)

    # Verify silent probes do NOT pollute _turn_touched
    mm._turn_touched.clear()
    silent = 0
    fired_unrel = []
    for uq in UNRELATED:
        hint = mm.prime_for_input(uq)
        if not hint:
            silent += 1
        else:
            fired_unrel.append((uq, hint[:140]))
    print(f"Slice 2 Unrelated Silence: {silent}/{len(UNRELATED)} ({100*silent/len(UNRELATED):.1f}%)", flush=True)
    print("WP5 _turn_touched after 30 silent probes:", list(mm._turn_touched), flush=True)
    if fired_unrel:
        print("  Fired on unrelated:", fired_unrel, flush=True)

    pref_hint = mm.prime_for_input(item06["question"])
    print("WP5 item_06 preference hint fired:", bool(pref_hint), f"len={len(pref_hint)}", flush=True)
    print("  Hint:", pref_hint.replace("\n", " | "), flush=True)
    assert len(mm._turn_touched) == 0, "prime_for_input leaked into _turn_touched!"
    assert silent >= 27, f"Silence rate below 90%: {silent}/30"
    assert pref_hint and "Session 051" in pref_hint, "Expected Session 051 hint on item_06!"
    print(f"ALL SLICE 2 LIVE PRODUCTION CHECKS PASSED in {time.monotonic()-t0:.1f}s!")
finally:
    shutil.rmtree(td, ignore_errors=True)
