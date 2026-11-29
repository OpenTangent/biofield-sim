#!/usr/bin/env python3
"""
biofield_sim v1.0.0 — Predeclared Reservoir Hyperparameter Grid (§6.2 follow-up (a)).
Evaluates the exact hyperparameter grids declared in §6.2 on a strictly disjoint
validation split (VAL_SEEDS = [100, 101, 102]) and reports held-out test performance
(TEST_SEEDS = [0, 1, 2, 3, 4], identical to v0.5.0) alongside the FULL grid.
"""
import itertools
import json
import time
from pathlib import Path
import numpy as np

from benchmark_v050 import (
    ESN, FHNLattice, Physarum,
    T_TOTAL, WASHOUT, K_MAX, SIGMAS, RIDGE,
    collect_states, memory_capacity, narma_score,
)

VAL_SEEDS = [100, 101, 102]
TEST_SEEDS = [0, 1, 2, 3, 4]


class PhysarumScaled(Physarum):
    def __init__(self, n_nodes, seed, in_scale=1.0, lam=0.05, gamma=0.2, **kwargs):
        super().__init__(n_nodes, seed, lam=lam, gamma=gamma, **kwargs)
        self.Win = self.Win * float(in_scale)


def eval_config(ctor_fn, seeds, sigmas):
    mc_by_s = {s: [] for s in sigmas}
    narma_vals = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        u_mc = rng.uniform(-0.5, 0.5, T_TOTAL)
        u_na = rng.uniform(0.0, 0.5, T_TOTAL)
        for s in sigmas:
            mc_by_s[s].append(float(memory_capacity(collect_states(ctor_fn(seed), u_mc, s, seed), u_mc)))
        narma_vals.append(float(narma_score(collect_states(ctor_fn(seed), u_na, 0.0, seed), u_na)))
    return {
        "mc_mean": {str(s): round(float(np.mean(mc_by_s[s])), 4) for s in sigmas},
        "mc_std": {str(s): round(float(np.std(mc_by_s[s])), 4) for s in sigmas},
        "narma_mean": round(float(np.mean(narma_vals)), 4),
        "narma_std": round(float(np.std(narma_vals)), 4),
    }


def run():
    t0 = time.time()
    fhn_grid = list(itertools.product([0.05, 0.2, 0.8], [0.02, 0.08, 0.25], [0.25, 1.0, 3.0]))
    phys_grid = list(itertools.product([0.5, 2.0, 8.0], [0.1, 0.5, 2.0], [0.02, 0.1, 0.4]))
    esn_grid = list(itertools.product([0.7, 0.9, 0.99], [0.15, 0.3, 0.6], [0.2, 0.5, 1.2]))

    out = {
        "version": "1.0.0",
        "protocol": {
            "T": T_TOTAL, "washout": WASHOUT, "k_max": K_MAX, "ridge": RIDGE,
            "val_seeds": VAL_SEEDS, "test_seeds": TEST_SEEDS, "sigmas": SIGMAS,
        },
        "grids": {"FHN": [], "PHYSARUM": [], "ESN_N64": []},
        "selected_test": {},
    }

    # 1. FHN validation grid (n=64)
    print("Evaluating FHN grid (27 configs, val seeds)...", flush=True)
    for g_gap, eps, in_scale in fhn_grid:
        res = eval_config(
            lambda s, g=g_gap, e=eps, sc=in_scale: FHNLattice(8, 8, s, g_gap=g, eps=e, in_scale=sc),
            VAL_SEEDS, [0.0],
        )
        out["grids"]["FHN"].append({"params": {"g_gap": g_gap, "eps": eps, "in_scale": in_scale}, "val": res})

    # 2. Physarum validation grid (15 nodes, ~61 edges)
    print("Evaluating PHYSARUM grid (27 configs, val seeds)...", flush=True)
    for in_scale, gamma, lam in phys_grid:
        res = eval_config(
            lambda s, sc=in_scale, g=gamma, l=lam: PhysarumScaled(15, s, in_scale=sc, gamma=g, lam=l),
            VAL_SEEDS, [0.0],
        )
        out["grids"]["PHYSARUM"].append({"params": {"in_scale": in_scale, "gamma": gamma, "lam": lam}, "val": res})

    # 3. Matched ESN validation grid (N=64)
    print("Evaluating ESN (N=64) grid (27 configs, val seeds)...", flush=True)
    for rho, leak, in_scale in esn_grid:
        res = eval_config(
            lambda s, r=rho, lk=leak, sc=in_scale: ESN(64, s, rho=r, leak=lk, in_scale=sc),
            VAL_SEEDS, [0.0],
        )
        out["grids"]["ESN_N64"].append({"params": {"rho": rho, "leak": leak, "in_scale": in_scale}, "val": res})

    # Select best on validation split (by MC(0) and by NARMA-10) and evaluate strictly on disjoint TEST_SEEDS
    best_fhn_mc = max(out["grids"]["FHN"], key=lambda x: x["val"]["mc_mean"]["0.0"])
    best_fhn_na = min(out["grids"]["FHN"], key=lambda x: x["val"]["narma_mean"])
    best_phy_mc = max(out["grids"]["PHYSARUM"], key=lambda x: x["val"]["mc_mean"]["0.0"])
    best_phy_na = min(out["grids"]["PHYSARUM"], key=lambda x: x["val"]["narma_mean"])
    best_esn_mc = max(out["grids"]["ESN_N64"], key=lambda x: x["val"]["mc_mean"]["0.0"])
    best_esn_na = min(out["grids"]["ESN_N64"], key=lambda x: x["val"]["narma_mean"])

    def _run_test(label, params, ctor):
        r = eval_config(ctor, TEST_SEEDS, SIGMAS)
        out["selected_test"][label] = {"params": params, "test": r}
        print(
            f"  TEST {label:16s} params={params} -> "
            f"MC(0)={r['mc_mean']['0.0']:.2f}±{r['mc_std']['0.0']:.2f}, "
            f"MC(0.1)={r['mc_mean']['0.1']:.2f}, MC(0.2)={r['mc_mean']['0.2']:.2f}, "
            f"NARMA10={r['narma_mean']:.3f}±{r['narma_std']:.3f}",
            flush=True,
        )

    print("\n=== HELD-OUT TEST EVALUATION (disjoint seeds 0..4) ===", flush=True)
    p = best_fhn_mc["params"]
    _run_test("FHN_best_MC", p, lambda s, p=p: FHNLattice(8, 8, s, **p))
    p = best_fhn_na["params"]
    _run_test("FHN_best_NARMA", p, lambda s, p=p: FHNLattice(8, 8, s, **p))
    p = best_phy_mc["params"]
    _run_test("PHYS_best_MC", p, lambda s, p=p: PhysarumScaled(15, s, **p))
    p = best_phy_na["params"]
    _run_test("PHYS_best_NARMA", p, lambda s, p=p: PhysarumScaled(15, s, **p))
    p = best_esn_mc["params"]
    _run_test("ESN64_best_MC", p, lambda s, p=p: ESN(64, s, **p))
    p = best_esn_na["params"]
    _run_test("ESN64_best_NARMA", p, lambda s, p=p: ESN(64, s, **p))

    out["execution_time_sec"] = round(time.time() - t0, 2)
    out_path = Path(__file__).resolve().parent / "benchmark_results_reservoir_grid_v100.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWritten {out_path.name} in {out['execution_time_sec']}s", flush=True)


if __name__ == "__main__":
    run()
