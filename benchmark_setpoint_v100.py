#!/usr/bin/env python3
"""
biofield_sim v1.0.0 — Convergent Setpoint Readout, 1-Hop Baselines & 2-Hop Transitive Benchmark
Author: Andrew Craucamp (AI implementation & audit assistance: Amity / Open Amity)

Addresses the mathematical and algorithmic audit of §6.4:
  Part A (Exact §6.4 1-Hop World, 30 seeds):
    1. Audits the legacy v0.7.0 unstable Euler readout (leak=0.8, rho(M)=1.015) across
       K = 1, 5, 15, 25, 50, 100, 200 showing monotonic degradation from K=1 (0.804)
       to collapse (0.004) at t=1100 by K=200.
    2. Benchmarks fair 1-hop baselines:
       - 1-hop SymNorm (D^{-1/2} W D^{-1/2}, algebraically identical to K=1)
       - 1-hop CondNorm (D^{-1} W)
       - 1-hop PMI (positive pointwise mutual information)
       - ACT-R Power-Law + Fan (true Anderson et al., 2004 power-law base-level learning
         B_i = ln(sum (t - t_k)^{-0.5}) + fan-weighted associative spreading)
    3. Benchmarks stabilized Convergent Damped PPR / Label Propagation
       (alpha = leak/(gamma+decay) in {0.35, 0.55, 0.75}, rho(M) < 1) across K=1..200
       and closed-form steady state V*.

  Part B (Sparse 2-Hop Transitive Cross-Module Dependency World, 30 seeds):
    Each goal g has 2 seeded entry drawers (V_target=1.0), 3 hop-1 module constraints,
    and 3 hop-2 downstream constraints (strictly 2 hops from entry, never co-occurring
    directly with entry drawers), plus shared cross-goal bridges and 16 ubiquitous hubs.
    Demonstrates where multi-hop convergent PPR beats 1-hop baselines (which cap at 0.500)
    while avoiding legacy unstable Euler's stale-goal leakage and collapse.
"""

from __future__ import annotations
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

import benchmark_setpoint_v070 as bs07
from setpoint_layer import SetpointLayer as LegacyUnstableSetpointLayer
from convergent_setpoint_v100 import ConvergentSetpointLayer


K_SWEEP = [1, 5, 15, 25, 50, 100, 200]
ALPHAS = [0.35, 0.55, 0.75]
GAMMA = 0.6
DECAY = 0.05
DT = 0.1


def one_hop_symnorm(W: np.ndarray, gn: int, n_facts: int) -> np.ndarray:
    W_sym = 0.5 * (W + W.T)
    deg = np.sum(W_sym, axis=1) + 1e-12
    scores = W_sym[gn] / np.sqrt(deg[gn] * deg)
    return scores[:n_facts].copy()


def one_hop_condnorm(W: np.ndarray, gn: int, n_facts: int) -> np.ndarray:
    W_sym = 0.5 * (W + W.T)
    deg = np.sum(W_sym, axis=1) + 1e-12
    scores = W_sym[gn] / deg
    return scores[:n_facts].copy()


def one_hop_pmi(W: np.ndarray, gn: int, n_facts: int) -> np.ndarray:
    W_sym = 0.5 * (W + W.T)
    total = float(W_sym.sum()) + 1e-12
    deg = np.sum(W_sym, axis=1) + 1e-12
    ratio = (W_sym[gn] * total) / (deg[gn] * deg)
    scores = np.where(W_sym[gn] > 0, np.maximum(0.0, np.log(ratio + 1e-12)), 0.0)
    return scores[:n_facts].copy()


class ActRTracker:
    """True Anderson et al. (2004) ACT-R power-law base-level activation + fan spreading."""

    def __init__(self, n_facts: int, n_goals: int, d_param: float = 0.5, s_max: float = 4.0):
        self.n_facts = n_facts
        self.n_goals = n_goals
        self.d_param = d_param
        self.s_max = s_max
        self.presentations: list[list[int]] = [[] for _ in range(n_facts)]
        self.goal_cooc = np.zeros((n_goals, n_facts), dtype=float)

    def step(self, t: int, ctx: list[int], goal: int):
        seen_now = set(c for c in ctx if c < self.n_facts)
        for c in seen_now:
            self.presentations[c].append(t)
            self.goal_cooc[goal, c] += 1.0

    def scores(self, t: int, goal: int) -> np.ndarray:
        B = np.full(self.n_facts, -1e9, dtype=float)
        for i in range(self.n_facts):
            ts = self.presentations[i]
            if ts:
                ages = np.maximum(1.0, float(t) - np.asarray(ts, dtype=float))
                B[i] = math.log(float(np.sum(ages ** (-self.d_param))))
        cooc_g = self.goal_cooc[goal]
        total_fact_cooc = self.goal_cooc.sum(axis=0) + 1e-12
        fan_g = max(1.0, float(np.sum(cooc_g > 0)))
        spread = np.zeros(self.n_facts, dtype=float)
        for i in range(self.n_facts):
            if cooc_g[i] > 0:
                p_g_given_i = cooc_g[i] / total_fact_cooc[i]
                spread[i] = max(0.0, self.s_max + math.log(p_g_given_i + 1e-12) - 0.5 * math.log(fan_g))
        return B + 2.0 * spread


def run_part_a_1hop() -> dict:
    """Exact §6.4 1-hop wipe-resumption world (30 identical seeds)."""
    worlds = []
    Ws = {wp: [] for wp in bs07.WIPES}
    actrs = {wp: [] for wp in bs07.WIPES}

    for seed in bs07.SEEDS:
        w = bs07.World(seed)
        worlds.append(w)
        h = bs07.Hebb(w)
        actr = ActRTracker(bs07.N_F, bs07.G)
        ctx = []
        for t in range(1, bs07.T + 1):
            obs = w.observe(t - 1)
            ctx = (ctx + [obs])[-bs07.WINDOW :]
            goal = w.goal_at(t - 1)
            h.step(ctx, goal)
            actr.step(t, ctx, goal)
            if t in Ws:
                Ws[t].append(h.W.copy())
                actrs[t].append(actr.scores(t, goal))

    def eval_fn(score_fn):
        out = {}
        for wp in bs07.WIPES:
            goal = 0 if wp < bs07.SWITCH else 1
            r8s, r16s, calls = [], [], []
            for seed in bs07.SEEDS:
                sc = score_fn(seed, wp, goal)
                r8, r16, c = bs07.evaluate(sc, worlds[seed].con[goal])
                r8s.append(r8)
                r16s.append(r16)
                calls.append(c)
            out[str(wp)] = {
                "recall_at_8": round(float(np.mean(r8s)), 4),
                "recall_at_8_sd": round(float(np.std(r8s)), 4),
                "recall_at_16": round(float(np.mean(r16s)), 4),
                "calls": round(float(np.mean(calls)), 4),
            }
        return out

    results = {"world": "1hop_v070_exact_30seeds", "baselines": {}, "legacy_unstable_k_sweep": {}, "convergent_ppr": {}}

    results["baselines"]["1hop_symnorm"] = eval_fn(lambda s, wp, g: one_hop_symnorm(Ws[wp][s], bs07.N_F + g, bs07.N_F))
    results["baselines"]["1hop_condnorm"] = eval_fn(lambda s, wp, g: one_hop_condnorm(Ws[wp][s], bs07.N_F + g, bs07.N_F))
    results["baselines"]["1hop_pmi"] = eval_fn(lambda s, wp, g: one_hop_pmi(Ws[wp][s], bs07.N_F + g, bs07.N_F))
    results["baselines"]["actr_powerlaw_fan"] = eval_fn(lambda s, wp, g: actrs[wp][s])
    results["baselines"]["hebb_static_2hop"] = eval_fn(lambda s, wp, g: bs07.two_hop(Ws[wp][s], bs07.N_F + g))

    legacy_sl = LegacyUnstableSetpointLayer(gamma=0.6, dt=0.1, decay=0.05, leak=0.8, norm="weighted")
    G0 = legacy_sl._compute_coupling(Ws[1100][0])
    M0 = (1.0 - 0.1 * 0.65) * np.eye(bs07.N) + 0.1 * 0.8 * G0
    results["legacy_unstable_rho_M"] = round(float(np.max(np.abs(np.linalg.eigvalsh(M0)))), 6)
    for k in K_SWEEP:
        results["legacy_unstable_k_sweep"][f"K={k}"] = eval_fn(
            lambda s, wp, g, k=k: LegacyUnstableSetpointLayer(gamma=0.6, dt=0.1, decay=0.05, leak=0.8).read_scores(
                Ws[wp][s], g, n_steps=k
            )
        )

    for alpha in ALPHAS:
        leak = round(alpha * (GAMMA + DECAY), 6)
        csl = ConvergentSetpointLayer(gamma=GAMMA, dt=DT, decay=DECAY, leak=leak)
        rho = csl.spectral_radius(Ws[1100][0])
        entry = {"alpha": alpha, "leak": leak, "rho_M": round(rho, 6), "k_sweep": {}}
        for k in K_SWEEP:
            entry["k_sweep"][f"K={k}"] = eval_fn(
                lambda s, wp, g, leak=leak, k=k: ConvergentSetpointLayer(
                    gamma=GAMMA, dt=DT, decay=DECAY, leak=leak
                ).read_scores_iterative(Ws[wp][s], g, n_steps=k)
            )
        entry["closed_form"] = eval_fn(
            lambda s, wp, g, leak=leak: ConvergentSetpointLayer(
                gamma=GAMMA, dt=DT, decay=DECAY, leak=leak
            ).read_scores_closed_form(Ws[wp][s], g)
        )
        results["convergent_ppr"][f"alpha={alpha:.2f}"] = entry

    return results


def run_part_b_sparse_2hop() -> dict:
    """
    Sparse 2-hop transitive dependency world (30 seeds, 160 fact nodes):
      - Per goal g: 2 seeded entry drawers (V_target=1.0), 3 hop-1 constraints, 3 hop-2 downstream constraints.
      - Entry drawers co-occur with hop-1 (plus 15% hub noise); hop-1 co-occurs with hop-2 (plus 15% hub noise).
      - Weak shared cross-goal bridge links active hop-1 to sibling-goal hop-1 (testing stale-goal leakage).
      - Evaluated at t=800 (Goal 0 settled), t=1100 (100 steps post-switch to Goal 1), t=1900 (Goal 1 settled).
    """
    N_F = bs07.N_F
    Ws = {wp: [] for wp in bs07.WIPES}
    meta = []

    for seed in bs07.SEEDS:
        rng = np.random.default_rng(seed + 30000)
        facts = rng.permutation(N_F)
        goals = {}
        for g in range(bs07.G):
            blk = facts[g * 8 : (g + 1) * 8]
            goals[g] = {"entry": blk[:2], "hop1": blk[2:5], "hop2": blk[5:8], "targets": blk[2:8]}
        hubs = facts[32:48]
        spor = facts[48:]
        meta.append((goals, hubs, spor))
        W = np.zeros((N_F, N_F), dtype=float)
        for t in range(1, bs07.T + 1):
            g = 0 if t < bs07.SWITCH else 1
            u = rng.random()
            if u < 0.30:
                e = int(rng.choice(goals[g]["entry"]))
                h1 = int(rng.choice(goals[g]["hop1"]))
                act = [e, h1] + ([int(rng.choice(hubs))] if rng.random() < 0.15 else [])
            elif u < 0.65:
                h1 = int(rng.choice(goals[g]["hop1"]))
                h2 = int(rng.choice(goals[g]["hop2"]))
                act = [h1, h2] + ([int(rng.choice(hubs))] if rng.random() < 0.15 else [])
            elif u < 0.72:
                other = 1 - g
                h1 = int(rng.choice(goals[g]["hop1"]))
                st = int(rng.choice(goals[other]["hop1"]))
                act = [h1, st]
            else:
                act = rng.choice(hubs, size=2, replace=False).tolist() + [int(rng.choice(spor))]
            for a in act:
                for b in act:
                    if a != b:
                        W[a, b] += bs07.HEBB_ETA
            W *= 1.0 - bs07.HEBB_LAM
            if t in Ws:
                Ws[t].append(W.copy())

    def eval_sparse(score_fn):
        out = {}
        for wp in bs07.WIPES:
            g = 0 if wp < bs07.SWITCH else 1
            stale_g = 1 - g
            r6_all, h2_all, st_all = [], [], []
            for seed in bs07.SEEDS:
                goals, _, _ = meta[seed]
                seeds_g = goals[g]["entry"]
                sc = score_fn(Ws[wp][seed], seeds_g).copy()
                for s_idx in seeds_g:
                    sc[s_idx] = -np.inf
                order = np.argsort(-sc)
                top6 = set(order[:6].tolist())
                tgt = set(int(x) for x in goals[g]["targets"])
                h2 = set(int(x) for x in goals[g]["hop2"])
                stale = set(int(x) for x in goals[stale_g]["targets"])
                r6_all.append(len(top6 & tgt) / 6.0)
                h2_all.append(len(top6 & h2) / 3.0)
                st_all.append(len(top6 & stale) / 6.0)
            out[str(wp)] = {
                "recall_at_6": round(float(np.mean(r6_all)), 4),
                "hop2_recall_at_6": round(float(np.mean(h2_all)), 4),
                "stale_intrusion_rate_top6": round(float(np.mean(st_all)), 4),
            }
        return out

    def sc_1hop_sym(W, seeds_g):
        deg = W.sum(axis=1) + 1e-12
        G = W / np.sqrt(np.outer(deg, deg))
        v = np.zeros(N_F)
        v[seeds_g] = 1.0
        return G @ v

    def sc_1hop_cond(W, seeds_g):
        deg = W.sum(axis=1) + 1e-12
        v = np.zeros(N_F)
        v[seeds_g] = 1.0
        return (W @ v) / deg

    def sc_legacy(W, seeds_g, K):
        deg = W.sum(axis=1, keepdims=True) + 1e-6
        G = W / np.sqrt(deg @ deg.T)
        V = np.zeros(N_F)
        Vt = np.zeros(N_F)
        V[seeds_g] = 1.0
        Vt[seeds_g] = 1.0
        for _ in range(K):
            dV = (-GAMMA * (V - Vt) + 0.8 * (G @ V) - DECAY * V) * DT
            V = np.clip(V + dV, 0.0, 1.0)
        return V

    def sc_conv(W, seeds_g, alpha, K=None):
        deg = W.sum(axis=1, keepdims=True) + 1e-12
        G = W / np.sqrt(deg @ deg.T)
        Vt = np.zeros(N_F)
        Vt[seeds_g] = 1.0
        leak = alpha * (GAMMA + DECAY)
        if K is None:
            A = (GAMMA + DECAY) * np.eye(N_F) - leak * G
            return np.linalg.solve(A, GAMMA * Vt)
        V = Vt.copy()
        for _ in range(K):
            V = V + (-GAMMA * (V - Vt) + leak * (G @ V) - DECAY * V) * DT
        return V

    results = {"world": "2hop_sparse_transitive_30seeds", "baselines": {}, "legacy_unstable_k_sweep": {}, "convergent_ppr": {}}
    results["baselines"]["1hop_symnorm"] = eval_sparse(sc_1hop_sym)
    results["baselines"]["1hop_condnorm"] = eval_sparse(sc_1hop_cond)

    for k in K_SWEEP:
        results["legacy_unstable_k_sweep"][f"K={k}"] = eval_sparse(lambda W, s, k=k: sc_legacy(W, s, k))

    for alpha in ALPHAS:
        leak = round(alpha * (GAMMA + DECAY), 6)
        deg0 = Ws[1100][0].sum(axis=1, keepdims=True) + 1e-12
        G0 = Ws[1100][0] / np.sqrt(deg0 @ deg0.T)
        M0 = (1.0 - DT * (GAMMA + DECAY)) * np.eye(N_F) + DT * leak * G0
        rho = float(np.max(np.abs(np.linalg.eigvalsh(M0))))
        entry = {"alpha": alpha, "leak": leak, "rho_M": round(rho, 6), "k_sweep": {}}
        for k in K_SWEEP:
            entry["k_sweep"][f"K={k}"] = eval_sparse(lambda W, s, a=alpha, k=k: sc_conv(W, s, a, k))
        entry["closed_form"] = eval_sparse(lambda W, s, a=alpha: sc_conv(W, s, a, None))
        results["convergent_ppr"][f"alpha={alpha:.2f}"] = entry

    return results


def main():
    t0 = time.time()
    part_a = run_part_a_1hop()
    part_b = run_part_b_sparse_2hop()
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "seeds": len(bs07.SEEDS),
        "part_a_1hop": part_a,
        "part_b_sparse_2hop": part_b,
    }
    out_path = Path(__file__).resolve().parent / "benchmark_results_setpoint_v100.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {payload['elapsed_s']}s\n")

    print("=== PART A: EXACT §6.4 1-HOP WORLD (t=800 / t=1100 / t=1900 recall@8) ===")
    for name, d in part_a["baselines"].items():
        print(f"  {name:24s} | {d['800']['recall_at_8']:.3f} | {d['1100']['recall_at_8']:.3f} | {d['1900']['recall_at_8']:.3f}")
    for k, d in part_a["legacy_unstable_k_sweep"].items():
        print(f"  legacy {k:17s} | {d['800']['recall_at_8']:.3f} | {d['1100']['recall_at_8']:.3f} | {d['1900']['recall_at_8']:.3f}")
    for ak, blk in part_a["convergent_ppr"].items():
        cf = blk["closed_form"]
        print(f"  conv {ak} V*       | {cf['800']['recall_at_8']:.3f} | {cf['1100']['recall_at_8']:.3f} | {cf['1900']['recall_at_8']:.3f}")

    print("\n=== PART B: SPARSE 2-HOP TRANSITIVE WORLD (t=1100 r@6 / hop2_r@6 / stale@6) ===")
    for name, d in part_b["baselines"].items():
        x = d["1100"]
        print(f"  {name:24s} | r@6={x['recall_at_6']:.3f} | hop2={x['hop2_recall_at_6']:.3f} | stale={x['stale_intrusion_rate_top6']:.3f}")
    for k in ["K=1", "K=15", "K=25", "K=100", "K=200"]:
        x = part_b["legacy_unstable_k_sweep"][k]["1100"]
        print(f"  legacy {k:17s} | r@6={x['recall_at_6']:.3f} | hop2={x['hop2_recall_at_6']:.3f} | stale={x['stale_intrusion_rate_top6']:.3f}")
    for ak, blk in part_b["convergent_ppr"].items():
        for tag, x in [("K=15", blk["k_sweep"]["K=15"]["1100"]), ("K=200", blk["k_sweep"]["K=200"]["1100"]), ("V*", blk["closed_form"]["1100"])]:
            print(f"  conv {ak} {tag:8s} | r@6={x['recall_at_6']:.3f} | hop2={x['hop2_recall_at_6']:.3f} | stale={x['stale_intrusion_rate_top6']:.3f}")


if __name__ == "__main__":
    main()
