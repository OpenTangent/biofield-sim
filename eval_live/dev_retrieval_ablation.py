#!/usr/bin/env python3
"""
Zero-cost ($0.00) offline retrieval ablation on LongMemEval DEV POOL ONLY.
Strictly asserts ZERO overlap with heldout_pool_ids (399 items remain completely untouched).

Compares retrieval arms with MATCHED slot budgets:
  Top-5 arms:
    1. dense              : v0.3.9 baseline (ChromaDB all-MiniLM-L6-v2 only)
    2. bm25               : SQLite FTS5 (porter unicode61) lexical BM25 only
    3. hybrid_eq          : Dense + FTS5 BM25 equal RRF (1.0 / 1.0, k=60)
    4. hybrid_w06         : Dense + FTS5 BM25 weighted RRF (1.0 / 0.6, k=60)
  Matched Top-7 arms (fair control for +2 associative slots):
    5. hybrid_w06_top7    : Pure weighted RRF top-7
    6. hybrid_morpho_5p2  : Top-5 weighted RRF + up to 2 NON-DISPLACING cross-session
                            morphological neighbours via sleep-consolidated graph relaxation
                            (filled from RRF rank 6+ if fewer than 2 cross-session attractors pass threshold)

Also measures snippet answer visibility: naive[:300] vs query-centered(300) vs query-centered(450).
"""
import argparse
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from chromadb.utils import embedding_functions

EVAL_ROOT = Path.home() / "Documents/Amity/Research/Morphological_Memory_Evaluation"
DATASET_PATH = EVAL_ROOT / "datasets/longmemeval_s_cleaned.json"
MANIFEST_PATH = EVAL_ROOT / "pilot_v039/dataset_split_manifest.json"
SEALED_KEY_PATH = EVAL_ROOT / "pilot_v039/pilot_12_sealed_key.json"

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "must", "shall", "can", "i", "me", "my", "we", "our", "you",
    "your", "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "what", "which", "who", "whom", "whose",
    "when", "where", "why", "how", "about", "into", "through", "during", "before",
    "after", "above", "below", "up", "down", "out", "off", "over", "under", "again",
    "then", "once", "here", "there", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "just", "now", "tell", "many", "much", "last",
    "previously", "mentioned", "talked", "discussed", "asked", "said", "remember",
    "did", "does", "get", "got", "go", "went", "make", "made", "take", "took",
}


def tokenize_query(q: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9']+", q.lower())
    filtered = [t.strip("'") for t in tokens if len(t.strip("'")) >= 2 and t.strip("'") not in STOPWORDS]
    return list(dict.fromkeys(filtered))


def build_fts_query(q: str) -> str:
    toks = tokenize_query(q)
    if not toks:
        toks = [t for t in re.findall(r"[A-Za-z0-9]+", q.lower()) if len(t) >= 2]
    if not toks:
        return ""
    return " OR ".join(f'"{t}"' for t in toks)


def chunk_sessions(raw_sessions, raw_dates):
    drawers = []
    session_to_drawers = defaultdict(list)
    for s_idx, sess_turns in enumerate(raw_sessions):
        s_num = s_idx + 1
        s_date = str(raw_dates[s_idx]) if s_idx < len(raw_dates) else "Unknown Date"
        blocks = []
        cur_lines = []
        cur_chars = 0
        for t in sess_turns:
            role_label = "User" if t.get("role") == "user" else "Assistant"
            line = f"{role_label}: {t.get('content', '')}"
            if cur_lines and (cur_chars + len(line) > 2200):
                blocks.append("\n\n".join(cur_lines))
                cur_lines = [line]
                cur_chars = len(line)
            else:
                cur_lines.append(line)
                cur_chars += len(line)
        if cur_lines:
            blocks.append("\n\n".join(cur_lines))
        if len(blocks) > 12:
            blocks = blocks[:11] + ["\n\n".join(blocks[11:])]

        for part_idx, body in enumerate(blocks, start=1):
            header = f"[Session {s_num:03d} | Date: {s_date} | Part {part_idx}/{len(blocks)}]\n"
            did = f"s{s_num:03d}_p{part_idx:02d}"
            drawers.append({
                "id": did,
                "session_num": s_num,
                "date": s_date,
                "text": header + body,
            })
            session_to_drawers[s_num].append(did)
    return drawers, session_to_drawers


def extract_query_centered_snippet(text: str, query: str, max_len: int = 450) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_len:
        return clean
    toks = tokenize_query(query)
    if not toks:
        return clean[: max_len - 3] + "..."
    lower = clean.lower()
    positions = []
    for t in toks:
        start = 0
        while True:
            pos = lower.find(t, start)
            if pos == -1:
                break
            positions.append((pos, t))
            start = pos + len(t)
    if not positions:
        return clean[: max_len - 3] + "..."
    positions.sort()
    hdr_end = clean.find("]")
    header = clean[: hdr_end + 1] + " " if 0 < hdr_end < 70 else ""
    avail = max(80, max_len - len(header))

    best_score = (-1, -1)
    best_start = 0
    for pos, _ in positions:
        w_start = max(len(header), pos - avail // 3)
        w_end = min(len(clean), w_start + avail)
        window = lower[w_start:w_end]
        distinct = sum(1 for t in toks if t in window)
        total = sum(window.count(t) for t in toks)
        sc = (distinct, total)
        if sc > best_score:
            best_score = sc
            best_start = w_start

    if best_start <= len(header) + 15:
        return clean[: max_len - 3] + "..."
    end = min(len(clean), best_start + avail - 6)
    prefix = "..." if best_start > len(header) else ""
    suffix = "..." if end < len(clean) else ""
    return f"{header}{prefix}{clean[best_start:end]}{suffix}"


def build_cross_session_morpho_matrix(drawers, embeddings, sem_threshold=0.55, top_sem_k=3):
    """
    Build cross-session associative conductance matrix G for sleep-time semantic bridges.
    Strictly excludes intra-session chunk edges so spreading activation bridges DISTINCT sessions
    rather than crowding results with adjacent chunks of the same session.
    """
    n = len(drawers)
    id_to_idx = {d["id"]: i for i, d in enumerate(drawers)}
    W = np.zeros((n, n), dtype=np.float32)

    E = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    En = E / norms
    S = En @ En.T
    sess_nums = np.array([d["session_num"] for d in drawers])

    for i in range(n):
        row = S[i].copy()
        row[sess_nums == sess_nums[i]] = -1.0
        k = min(top_sem_k, n - 1)
        if k <= 0:
            continue
        top_idx = np.argpartition(-row, k)[:k]
        for j in top_idx:
            sim = float(row[j])
            if sim >= sem_threshold:
                if sim > W[i, j]:
                    W[i, j] = sim
                    W[j, i] = sim

    deg = np.sum(W, axis=1, keepdims=True) + 1e-6
    G = W / np.sqrt(deg @ deg.T)
    return G, id_to_idx


def relax_from_seeds(G, seed_weights: dict[int, float], gamma=0.6, leak=0.8, dissipation=0.05, dt=0.1, n_steps=25):
    n = G.shape[0]
    V = np.zeros(n, dtype=np.float32)
    V_target = np.zeros(n, dtype=np.float32)
    for idx, w in seed_weights.items():
        V[idx] = w
        V_target[idx] = w
    for _ in range(n_steps):
        dV = (-gamma * (V - V_target) + leak * (G @ V) - dissipation * V) * dt
        V = np.clip(V + dV, 0.0, 1.0)
    return V


def rrf_fuse(dense_ranked, bm25_ranked, w_dense=1.0, w_bm25=0.6, k_rrf=60.0):
    scores = defaultdict(float)
    for rank, did in enumerate(dense_ranked[:30], start=1):
        scores[did] += w_dense / (k_rrf + rank)
    for rank, did in enumerate(bm25_ranked[:30], start=1):
        scores[did] += w_bm25 / (k_rrf + rank)
    return sorted(scores.keys(), key=lambda d: (-scores[d], d)), scores


def evaluate_item(item, ef):
    raw_sessions = item["haystack_sessions"]
    raw_dates = item["haystack_dates"]
    raw_sess_ids = item["haystack_session_ids"]
    ans_sess_set = set(item.get("answer_session_ids") or [])
    gold_sessions = {i + 1 for i, sid in enumerate(raw_sess_ids) if sid in ans_sess_set or str(sid).startswith("answer_")}
    question = str(item["question"])
    answer_str = str(item.get("answer") or "")

    drawers, _ = chunk_sessions(raw_sessions, raw_dates)
    texts = [d["text"] for d in drawers]
    ids = [d["id"] for d in drawers]
    id_to_drawer = {d["id"]: d for d in drawers}

    doc_embs = np.asarray(ef(texts), dtype=np.float32)
    q_emb = np.asarray(ef([question])[0], dtype=np.float32)
    doc_norms = np.linalg.norm(doc_embs, axis=1) + 1e-8
    q_norm = np.linalg.norm(q_emb) + 1e-8
    cos_sims = (doc_embs @ q_emb) / (doc_norms * q_norm)

    dense_ranked = [ids[i] for i in np.argsort(-cos_sims)]

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE docs USING fts5(drawer_id UNINDEXED, content, tokenize='porter unicode61')")
    conn.executemany("INSERT INTO docs (drawer_id, content) VALUES (?, ?)", [(d["id"], d["text"]) for d in drawers])
    fts_q = build_fts_query(question)
    bm25_ranked = []
    if fts_q:
        try:
            rows = conn.execute(
                "SELECT drawer_id, bm25(docs) AS score FROM docs WHERE docs MATCH ? ORDER BY score ASC LIMIT 50",
                (fts_q,),
            ).fetchall()
            bm25_ranked = [r[0] for r in rows]
        except sqlite3.OperationalError:
            bm25_ranked = []
    conn.close()

    hybrid_eq, _ = rrf_fuse(dense_ranked, bm25_ranked, w_dense=1.0, w_bm25=1.0)
    hybrid_w06, _ = rrf_fuse(dense_ranked, bm25_ranked, w_dense=1.0, w_bm25=0.6)

    # Non-displacing cross-session morphological expansion (Top-5 hybrid_w06 + up to 2 cross-session attractors)
    G, id_to_idx = build_cross_session_morpho_matrix(drawers, doc_embs, sem_threshold=0.55, top_sem_k=3)
    top5 = hybrid_w06[:5]
    top5_sess = {id_to_drawer[d]["session_num"] for d in top5}
    seed_weights = {id_to_idx[d]: max(0.5, 1.15 - 0.15 * r) for r, d in enumerate(top5[:3], start=1)}
    V = relax_from_seeds(G, seed_weights)

    morpho_extras = []
    seen_extra_sess = set(top5_sess)
    for idx in np.argsort(-V):
        if len(morpho_extras) >= 2:
            break
        if V[idx] < 0.25:
            break
        did = drawers[idx]["id"]
        snum = drawers[idx]["session_num"]
        if did not in top5 and snum not in seen_extra_sess:
            morpho_extras.append(did)
            seen_extra_sess.add(snum)

    # Fair matched-7 budget: fill any remaining slots up to 7 from hybrid_w06[5:]
    hybrid_morpho_5p2 = list(top5) + morpho_extras
    for d in hybrid_w06[5:]:
        if len(hybrid_morpho_5p2) >= 7:
            break
        if d not in hybrid_morpho_5p2:
            hybrid_morpho_5p2.append(d)

    def score_ranking(ranked_ids, k_eval=5):
        topk = ranked_ids[:k_eval]
        topk_sessions = {id_to_drawer[d]["session_num"] for d in topk}
        top1_session = id_to_drawer[ranked_ids[0]]["session_num"] if ranked_ids else None
        any_rk = int(bool(topk_sessions & gold_sessions))
        all_rk = int(gold_sessions.issubset(topk_sessions)) if gold_sessions else 0
        any_r1 = int(top1_session in gold_sessions)
        mrr = 0.0
        for r, d in enumerate(ranked_ids[:20], start=1):
            if id_to_drawer[d]["session_num"] in gold_sessions:
                mrr = 1.0 / r
                break
        naive300 = cent300 = cent450 = None
        ans_toks = [t for t in tokenize_query(answer_str) if len(t) >= 3]
        for d in topk:
            if id_to_drawer[d]["session_num"] in gold_sessions:
                txt = id_to_drawer[d]["text"]
                if ans_toks:
                    naive300 = int(any(t in re.sub(r"\s+", " ", txt).strip()[:297].lower() for t in ans_toks))
                    cent300 = int(any(t in extract_query_centered_snippet(txt, question, 300).lower() for t in ans_toks))
                    cent450 = int(any(t in extract_query_centered_snippet(txt, question, 450).lower() for t in ans_toks))
                break
        return {
            "any_rk": any_rk,
            "all_rk": all_rk,
            "any_r1": any_r1,
            "mrr": mrr,
            "naive300": naive300,
            "cent300": cent300,
            "cent450": cent450,
            "morpho_extras_count": len(morpho_extras),
        }

    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "gold_sessions": sorted(gold_sessions),
        "n_gold": len(gold_sessions),
        "arms": {
            "dense@5": score_ranking(dense_ranked, 5),
            "bm25@5": score_ranking(bm25_ranked, 5),
            "hybrid_eq@5": score_ranking(hybrid_eq, 5),
            "hybrid_w06@5": score_ranking(hybrid_w06, 5),
            "hybrid_w06@7": score_ranking(hybrid_w06, 7),
            "hybrid_morpho_5p2@7": score_ranking(hybrid_morpho_5p2, 7),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot10", "dev40", "dev_all"], default="dev40")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dev_ids = set(manifest["dev_pool_ids"])
    heldout_ids = set(manifest["heldout_pool_ids"])
    assert not (dev_ids & heldout_ids), "CRITICAL: overlap between dev and heldout pools!"

    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    by_qid = {str(x["question_id"]): x for x in data}

    if args.mode == "pilot10":
        sealed = json.loads(SEALED_KEY_PATH.read_text(encoding="utf-8"))
        target_qids = [x["raw_question_id"] for x in sealed if not x["is_abstention"]]
    else:
        # Stratified sample across all 6 question types from non-abstention dev pool
        by_t = defaultdict(list)
        for qid in manifest["dev_pool_ids"]:
            if not qid.endswith("_abs"):
                by_t[by_qid[qid]["question_type"]].append(qid)
        if args.mode == "dev40":
            target_qids = []
            # Round-robin across all 6 types until 40 items
            ptrs = {t: 0 for t in sorted(by_t.keys())}
            types = sorted(by_t.keys())
            while len(target_qids) < 40:
                progressed = False
                for t in types:
                    if ptrs[t] < len(by_t[t]) and len(target_qids) < 40:
                        target_qids.append(by_t[t][ptrs[t]])
                        ptrs[t] += 1
                        progressed = True
                if not progressed:
                    break
        else:
            target_qids = [qid for qid in manifest["dev_pool_ids"] if not qid.endswith("_abs")]

    for qid in target_qids:
        assert qid in dev_ids and qid not in heldout_ids, f"LEAK GUARD TRIPPED: {qid}"

    ef = embedding_functions.DefaultEmbeddingFunction()
    t0 = time.monotonic()
    results = []
    for idx, qid in enumerate(target_qids, start=1):
        res = evaluate_item(by_qid[qid], ef)
        results.append(res)
        if idx % 5 == 0 or idx == len(target_qids):
            print(f"[{idx:2d}/{len(target_qids)}] elapsed={time.monotonic()-t0:.1f}s last={qid} ({res['question_type']})", flush=True)

    elapsed = time.monotonic() - t0
    print(f"\n=== SUMMARY ({args.mode}, n={len(results)}, elapsed={elapsed:.1f}s) ===")
    arms = ["dense@5", "bm25@5", "hybrid_eq@5", "hybrid_w06@5", "hybrid_w06@7", "hybrid_morpho_5p2@7"]
    for a in arms:
        any_rk = sum(r["arms"][a]["any_rk"] for r in results)
        all_rk = sum(r["arms"][a]["all_rk"] for r in results)
        any_r1 = sum(r["arms"][a]["any_r1"] for r in results)
        mrr = sum(r["arms"][a]["mrr"] for r in results) / len(results)
        n3 = [r["arms"][a]["naive300"] for r in results if r["arms"][a]["naive300"] is not None]
        c3 = [r["arms"][a]["cent300"] for r in results if r["arms"][a]["cent300"] is not None]
        c4 = [r["arms"][a]["cent450"] for r in results if r["arms"][a]["cent450"] is not None]
        p_n3 = 100.0 * sum(n3) / len(n3) if n3 else 0.0
        p_c3 = 100.0 * sum(c3) / len(c3) if c3 else 0.0
        p_c4 = 100.0 * sum(c4) / len(c4) if c4 else 0.0
        print(f"  {a:20s} | Any={any_rk:2d}/{len(results)} ({100*any_rk/len(results):5.1f}%) "
              f"| All={all_rk:2d}/{len(results)} ({100*all_rk/len(results):5.1f}%) "
              f"| R@1={any_r1:2d}/{len(results)} ({100*any_r1/len(results):5.1f}%) "
              f"| MRR={mrr:.3f} | Snip naive300={p_n3:4.1f}% cent300={p_c3:4.1f}% cent450={p_c4:4.1f}%")

    # Multi-session items only (n_gold >= 2)
    multi = [r for r in results if r["n_gold"] >= 2]
    if multi:
        print(f"\n=== MULTI-GOLD-SESSION ITEMS ONLY (n={len(multi)}) ===")
        for a in arms:
            any_rk = sum(r["arms"][a]["any_rk"] for r in multi)
            all_rk = sum(r["arms"][a]["all_rk"] for r in multi)
            print(f"  {a:20s} | Any={any_rk:2d}/{len(multi)} ({100*any_rk/len(multi):5.1f}%) | All={all_rk:2d}/{len(multi)} ({100*all_rk/len(multi):5.1f}%)")

    print("\n=== BY QUESTION TYPE (All / Any) ===")
    by_type = defaultdict(list)
    for r in results:
        by_type[r["question_type"]].append(r)
    for qtype, items in sorted(by_type.items()):
        parts = [f"{a}={sum(x['arms'][a]['all_rk'] for x in items)}/{sum(x['arms'][a]['any_rk'] for x in items)}" for a in arms]
        print(f"  {qtype:26s} (n={len(items):2d}): " + " | ".join(parts))

    if args.out:
        Path(args.out).write_text(json.dumps({"mode": args.mode, "n": len(results), "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
