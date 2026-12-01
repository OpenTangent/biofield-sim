import json
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import benchmark_setpoint_v070 as bs07
import benchmark_setpoint_v100 as bs100

data = json.loads((ROOT / "benchmark_results_setpoint_v100.json").read_text())

# Compute exact 30-seed SDs for Part B deterministically using identical world seeds
def compute_part_b_sds(ks):
    N_F = 90
    meta = []
    Ws_1100 = []
    for seed in bs07.SEEDS:
        rng = np.random.default_rng(7000 + seed)
        goals = {
            0: {"entry": [0, 1], "hop1": [2, 3, 4], "hop2": [5, 6, 7], "targets": [2, 3, 4, 5, 6, 7]},
            1: {"entry": [8, 9], "hop1": [10, 11, 12], "hop2": [13, 14, 15], "targets": [10, 11, 12, 13, 14, 15]},
        }
        hubs = list(range(16, 26))
        spor = list(range(26, N_F))
        meta.append(goals)
        W = np.zeros((N_F, N_F), dtype=float)
        for t in range(1, 1101):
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
        Ws_1100.append(W.copy())

    def eval_sd(score_fn):
        r6_all = []
        for seed in bs07.SEEDS:
            goals = meta[seed]
            seeds_g = goals[1]["entry"]
            sc = score_fn(Ws_1100[seed], seeds_g).copy()
            for s_idx in seeds_g:
                sc[s_idx] = -np.inf
            top6 = set(np.argsort(-sc)[:6].tolist())
            tgt = set(goals[1]["targets"])
            r6_all.append(len(top6 & tgt) / 6.0)
        return float(np.mean(r6_all)), float(np.std(r6_all))

    def sc_legacy(W, seeds_g, K):
        deg = W.sum(axis=1, keepdims=True) + 1e-6
        G = W / np.sqrt(deg @ deg.T)
        V = np.zeros(N_F); Vt = np.zeros(N_F)
        V[seeds_g] = 1.0; Vt[seeds_g] = 1.0
        for _ in range(K):
            dV = (-bs100.GAMMA * (V - Vt) + 0.8 * (G @ V) - bs100.DECAY * V) * bs100.DT
            V = np.clip(V + dV, 0.0, 1.0)
        return V

    def sc_conv(W, seeds_g, alpha, K=None):
        deg = W.sum(axis=1, keepdims=True) + 1e-12
        G = W / np.sqrt(deg @ deg.T)
        Vt = np.zeros(N_F); Vt[seeds_g] = 1.0
        leak = alpha * (bs100.GAMMA + bs100.DECAY)
        if K is None:
            A = (bs100.GAMMA + bs100.DECAY) * np.eye(N_F) - leak * G
            return np.linalg.solve(A, bs100.GAMMA * Vt)
        V = Vt.copy()
        for _ in range(K):
            V = V + (-bs100.GAMMA * (V - Vt) + leak * (G @ V) - bs100.DECAY * V) * bs100.DT
        return V

    sds = {"legacy": [], "alpha=0.35": [], "alpha=0.55": [], "alpha=0.75": []}
    for k in ks:
        _, s = eval_sd(lambda W, sg, k=k: sc_legacy(W, sg, k))
        sds["legacy"].append(s)
    for alpha in [0.35, 0.55, 0.75]:
        key = f"alpha={alpha:.2f}"
        for k in ks:
            _, s = eval_sd(lambda W, sg, a=alpha, k=k: sc_conv(W, sg, a, k))
            sds[key].append(s)
        _, s_cf = eval_sd(lambda W, sg, a=alpha: sc_conv(W, sg, a, None))
        sds[key].append(s_cf)
    return sds


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.2,
})

ks = [1, 5, 15, 25, 50, 100, 200]
# Log-spaced positions for K, plus an explicit V* column separated by a break
x_k = np.log10(np.array(ks, dtype=float))
x_vstar = np.log10(600.0)
x_all = np.append(x_k, x_vstar)
x_ticks = x_all
x_labels = [str(k) for k in ks] + ["V*"]

pb_sds = compute_part_b_sds(ks)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.8), dpi=300)
fig.patch.set_facecolor("white")

# --- Panel A: Part A (1-hop world, t=1100 post-switch) ---
pa = data["part_a_1hop"]
leg_a = np.array([pa["legacy_unstable_k_sweep"][f"K={k}"]["1100"]["recall_at_8"] for k in ks])
leg_a_sd = np.array([pa["legacy_unstable_k_sweep"][f"K={k}"]["1100"]["recall_at_8_sd"] for k in ks])

def get_pa_series(a_key):
    ys = [pa["convergent_ppr"][a_key]["k_sweep"][f"K={k}"]["1100"]["recall_at_8"] for k in ks]
    sds = [pa["convergent_ppr"][a_key]["k_sweep"][f"K={k}"]["1100"]["recall_at_8_sd"] for k in ks]
    ys.append(pa["convergent_ppr"][a_key]["closed_form"]["1100"]["recall_at_8"])
    sds.append(pa["convergent_ppr"][a_key]["closed_form"]["1100"]["recall_at_8_sd"])
    return np.array(ys), np.array(sds)

ppr35_a, ppr35_a_sd = get_pa_series("alpha=0.35")
ppr55_a, ppr55_a_sd = get_pa_series("alpha=0.55")
ppr75_a, ppr75_a_sd = get_pa_series("alpha=0.75")

b_cond = pa["baselines"]["1hop_condnorm"]["1100"]["recall_at_8"]
b_actr = pa["baselines"]["actr_powerlaw_fan"]["1100"]["recall_at_8"]
b_hebb = pa["baselines"]["hebb_static_2hop"]["1100"]["recall_at_8"]

# Shaded ±1 SD bands (clean subtle alpha so lines stay razor sharp)
ax1.fill_between(x_k, np.clip(leg_a - leg_a_sd, 0, 1), np.clip(leg_a + leg_a_sd, 0, 1), color="#dc2626", alpha=0.10)
ax1.fill_between(x_k, np.clip(ppr55_a[:-1] - ppr55_a_sd[:-1], 0, 1), np.clip(ppr55_a[:-1] + ppr55_a_sd[:-1], 0, 1), color="#7c3aed", alpha=0.12)
ax1.fill_between(x_k, np.clip(ppr35_a[:-1] - ppr35_a_sd[:-1], 0, 1), np.clip(ppr35_a[:-1] + ppr35_a_sd[:-1], 0, 1), color="#2563eb", alpha=0.08)

from decimal import Decimal, ROUND_HALF_UP

def fmt3(x):
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

ax1.plot(x_k, leg_a, marker="X", lw=2.5, ms=7.2, color="#dc2626", ls="--", label="Legacy Euler v0.7.0 (ρ=1.015, UNSTABLE)")
ax1.plot(x_k, ppr35_a[:-1], marker="o", lw=2.1, ms=5.8, color="#2563eb", label=f"Convergent PPR α=0.35 (V*={fmt3(ppr35_a[-1])})")
ax1.plot(x_k, ppr55_a[:-1], marker="s", lw=2.3, ms=6.0, color="#7c3aed", label=f"Convergent PPR α=0.55 (V*={fmt3(ppr55_a[-1])})")
ax1.plot(x_k, ppr75_a[:-1], marker="^", lw=1.9, ms=5.8, color="#0ea5e9", ls="-.", label=f"Convergent PPR α=0.75 (V*={fmt3(ppr75_a[-1])})")

# Dotted connectors from K=200 to explicit closed-form V* marker with [0, 1]-clipped ±1 SD error bars
for y_arr, sd_arr, col, mk in [
    (ppr35_a, ppr35_a_sd, "#2563eb", "o"),
    (ppr55_a, ppr55_a_sd, "#7c3aed", "s"),
    (ppr75_a, ppr75_a_sd, "#0ea5e9", "^"),
]:
    y_val = float(y_arr[-1])
    sd_val = float(sd_arr[-1])
    yerr_lo = min(sd_val, max(0.0, y_val))
    yerr_hi = min(sd_val, max(0.0, 1.0 - y_val))
    ax1.plot([x_k[-1], x_vstar], [y_arr[-2], y_val], color=col, ls=":", lw=1.5)
    ax1.errorbar([x_vstar], [y_val], yerr=[[yerr_lo], [yerr_hi]], fmt=mk, ms=7.5, color=col,
                 mec="#0f172a", mew=0.9, capsize=3.0, elinewidth=1.1, zorder=6)

ax1.axvline(np.log10(340.0), color="#94a3b8", ls=":", lw=1.2)
ax1.axvspan(np.log10(340.0), np.log10(900.0), color="#f8fafc", alpha=0.85, zorder=0)

ax1.axhline(b_cond, color="#059669", ls=":", lw=1.9, label=f"1-Hop CondNorm / PMI ({b_cond:.3f}; t=800: 0.283)")
ax1.axhline(b_actr, color="#d97706", ls=":", lw=1.9, label=f"ACT-R–Inspired Power-Law + Bayes-PMI ({b_actr:.3f})")
ax1.axhline(b_hebb, color="#64748b", ls=":", lw=1.5, label=f"Static 2-Hop HEBB ({b_hebb:.3f})")

ax1.annotate("Supercritical collapse\n(r@8 = 0.004 at K=200)", xy=(x_k[-1], leg_a[-1]), xytext=(0.45, 0.08),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.6),
             fontsize=8.6, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.32", fc="#fef2f2", ec="#dc2626", lw=1.0))

ax1.text(0.50, 0.96, "1-hop baselines (CondNorm 0.883, ACT-R–inspired 0.850) suffice on 1-hop worlds",
         transform=ax1.transAxes, ha="center", va="top",
         fontsize=8.1, fontweight="bold", color="#065f46",
         bbox=dict(boxstyle="round,pad=0.28", fc="#ecfdf5", ec="#059669", lw=0.9))

ax1.set_title("A. 1-Hop Synthetic World (t = 1100 Post-Switch, 30 Seeds ±1 SD)")
ax1.set_xlabel("Iteration Steps K (Log-Spaced)  →  Exact Closed-Form V*")
ax1.set_ylabel("Recall@8 (Higher is Better)")
ax1.set_xticks(x_ticks)
ax1.set_xticklabels(x_labels)
ax1.set_xlim(-0.12, np.log10(880.0))
ax1.set_ylim(-0.05, 1.08)
ax1.grid(True, alpha=0.26, linestyle="--")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, framealpha=0.96, ncol=2)

# --- Panel B: Part B (Sparse 2-hop transitive world, t=1100 post-switch) ---
pb = data["part_b_sparse_2hop"]
leg_b = np.array([pb["legacy_unstable_k_sweep"][f"K={k}"]["1100"]["recall_at_6"] for k in ks])
leg_b_sd = np.array(pb_sds["legacy"])
leg_stale = np.array([pb["legacy_unstable_k_sweep"][f"K={k}"]["1100"]["stale_intrusion_rate_top6"] for k in ks])

def get_pb_series(a_key):
    ys = [pb["convergent_ppr"][a_key]["k_sweep"][f"K={k}"]["1100"]["recall_at_6"] for k in ks]
    ys.append(pb["convergent_ppr"][a_key]["closed_form"]["1100"]["recall_at_6"])
    return np.array(ys), np.array(pb_sds[a_key])

ppr35_b, ppr35_b_sd = get_pb_series("alpha=0.35")
ppr55_b, ppr55_b_sd = get_pb_series("alpha=0.55")
ppr75_b, ppr75_b_sd = get_pb_series("alpha=0.75")
b_1hop_2 = pb["baselines"]["1hop_symnorm"]["1100"]["recall_at_6"]

# Shaded ±1 SD bands
ax2.fill_between(x_k, np.clip(leg_b - leg_b_sd, 0, 1), np.clip(leg_b + leg_b_sd, 0, 1), color="#dc2626", alpha=0.10)
ax2.fill_between(x_k, np.clip(ppr55_b[:-1] - ppr55_b_sd[:-1], 0, 1), np.clip(ppr55_b[:-1] + ppr55_b_sd[:-1], 0, 1), color="#7c3aed", alpha=0.12)
ax2.fill_between(x_k, np.clip(ppr75_b[:-1] - ppr75_b_sd[:-1], 0, 1), np.clip(ppr75_b[:-1] + ppr75_b_sd[:-1], 0, 1), color="#0ea5e9", alpha=0.09)

ax2.plot(x_k, leg_b, marker="X", lw=2.5, ms=7.2, color="#dc2626", ls="--", label="Legacy Euler v0.7.0 (ρ=1.015, UNSTABLE)")
ax2.plot(x_k, ppr55_b[:-1], marker="s", lw=2.4, ms=6.2, color="#7c3aed", label=f"Convergent PPR α=0.55 (V*={ppr55_b[-1]:.3f}, stale .011)")
ax2.plot(x_k, ppr35_b[:-1], marker="o", lw=2.0, ms=5.8, color="#2563eb", label=f"Convergent PPR α=0.35 (V*={ppr35_b[-1]:.3f}, stale .000)")
ax2.plot(x_k, ppr75_b[:-1], marker="^", lw=1.9, ms=5.8, color="#0ea5e9", ls="-.", label=f"Convergent PPR α=0.75 (peak .978 @K=100; V*={ppr75_b[-1]:.3f})")
ax2.axhline(b_1hop_2, color="#059669", ls=":", lw=2.0, label="1-Hop SymNorm/CondNorm Hard Cap (0.500)")
ax2.plot(x_k, leg_stale, marker="d", lw=1.7, ms=5.5, color="#f97316", ls=":", label="Legacy Stale Goal-0 Leak (peaks 0.317 @K=100)")

for y_arr, sd_arr, col, mk, dx in [
    (ppr35_b, ppr35_b_sd, "#2563eb", "o", -0.025),
    (ppr55_b, ppr55_b_sd, "#7c3aed", "s", 0.0),
    (ppr75_b, ppr75_b_sd, "#0ea5e9", "^", +0.025),
]:
    y_val = float(y_arr[-1])
    sd_val = float(sd_arr[-1])
    yerr_lo = min(sd_val, max(0.0, y_val))
    yerr_hi = min(sd_val, max(0.0, 1.0 - y_val))
    ax2.plot([x_k[-1], x_vstar + dx], [y_arr[-2], y_val], color=col, ls=":", lw=1.5)
    ax2.errorbar([x_vstar + dx], [y_val], yerr=[[yerr_lo], [yerr_hi]], fmt=mk, ms=7.3, color=col,
                 mec="#0f172a", mew=0.9, capsize=2.8, elinewidth=1.1, zorder=6)

ax2.axvline(np.log10(340.0), color="#94a3b8", ls=":", lw=1.2)
ax2.axvspan(np.log10(340.0), np.log10(900.0), color="#f8fafc", alpha=0.85, zorder=0)

ax2.annotate("α=0.55 monotonic → V*=0.956\n(α=0.75 peaks 0.978 @K=100,\nnot converged @K=200 → V*=0.956)",
             xy=(x_vstar - 0.02, ppr55_b[-1] - 0.01), xytext=(0.00, 0.80),
             arrowprops=dict(arrowstyle="->", color="#5b21b6", lw=1.5, connectionstyle="arc3,rad=-0.12"),
             fontsize=7.8, fontweight="bold", color="#4c1d95",
             bbox=dict(boxstyle="round,pad=0.28", fc="#f5f3ff", ec="#7c3aed", lw=1.0))

ax2.annotate("Unstable divergence:\n0.317 stale leak (K=100)\n& collapse to 0.133 (K=200)",
             xy=(x_k[-1], leg_b[-1]), xytext=(0.06, 0.14),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.6),
             fontsize=8.3, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.30", fc="#fef2f2", ec="#dc2626", lw=1.0))

ax2.set_title("B. Sparse 2-Hop Transitive World (t = 1100 Post-Switch, 30 Seeds ±1 SD)")
ax2.set_xlabel("Iteration Steps K (Log-Spaced)  →  Exact Closed-Form V*")
ax2.set_ylabel("Recall@6 / Stale Intrusion Rate")
ax2.set_xticks(x_ticks)
ax2.set_xticklabels(x_labels)
ax2.set_xlim(-0.12, np.log10(880.0))
ax2.set_ylim(-0.05, 1.08)
ax2.grid(True, alpha=0.26, linestyle="--")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, framealpha=0.96, ncol=2)

fig.suptitle("Mathematical Stabilization of Goal-Conditioned Setpoint Readout (v0.7.0 Unstable Euler vs. v1.0.0 Convergent PPR)",
             fontsize=12.8, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.94])
out = ROOT / "paper/figure2_setpoint_convergence.png"
plt.savefig(out, dpi=300)
print("Saved:", out)
