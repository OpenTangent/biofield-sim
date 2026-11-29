import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "benchmark_results_setpoint_v100.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "legend.fontsize": 8.4,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.6), dpi=300)
fig.patch.set_facecolor("white")

ks = [1, 5, 15, 25, 50, 100, 200]
x_idx = np.arange(len(ks))
x_labels = [str(k) for k in ks]

# --- Panel A: Part A (1-hop world, t=1100 post-switch) ---
pa = data["part_a_1hop"]
leg_a = [pa["legacy_unstable_k_sweep"][f"K={k}"]["1100"]["recall_at_8"] for k in ks]
ppr35_a = [pa["convergent_ppr"]["alpha=0.35"]["k_sweep"][f"K={k}"]["1100"]["recall_at_8"] for k in ks]
ppr55_a = [pa["convergent_ppr"]["alpha=0.55"]["k_sweep"][f"K={k}"]["1100"]["recall_at_8"] for k in ks]
ppr75_a = [pa["convergent_ppr"]["alpha=0.75"]["k_sweep"][f"K={k}"]["1100"]["recall_at_8"] for k in ks]

b_cond = pa["baselines"]["1hop_condnorm"]["1100"]["recall_at_8"]
b_actr = pa["baselines"]["actr_powerlaw_fan"]["1100"]["recall_at_8"]
b_hebb = pa["baselines"]["hebb_static_2hop"]["1100"]["recall_at_8"]

ax1.plot(x_idx, leg_a, marker="X", lw=2.6, ms=7.5, color="#dc2626", ls="--", label="Legacy Euler v0.7.0 (rho=1.015, UNSTABLE)")
ax1.plot(x_idx, ppr35_a, marker="o", lw=2.2, ms=6, color="#2563eb", label="Convergent PPR alpha=0.35 (rho=0.958)")
ax1.plot(x_idx, ppr55_a, marker="s", lw=2.2, ms=6, color="#7c3aed", label="Convergent PPR alpha=0.55 (rho=0.971)")
ax1.plot(x_idx, ppr75_a, marker="^", lw=1.9, ms=6, color="#0ea5e9", ls="-.", label="Convergent PPR alpha=0.75 (rho=0.984)")
ax1.axhline(b_cond, color="#059669", ls=":", lw=1.9, label=f"1-hop CondNorm / PMI ({b_cond:.3f})")
ax1.axhline(b_actr, color="#d97706", ls=":", lw=1.9, label=f"True Power-Law ACT-R + Fan ({b_actr:.3f})")
ax1.axhline(b_hebb, color="#64748b", ls=":", lw=1.6, label=f"Static 2-hop HEBB ({b_hebb:.3f})")

ax1.annotate("Supercritical collapse\n(r@8 = 0.004 at K=200)", xy=(6, leg_a[-1]), xytext=(1.55, 0.11),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.7),
             fontsize=9.0, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#dc2626", lw=1.1))

ax1.text(0.15, 0.94, "1-hop baselines (CondNorm 0.883, ACT-R 0.850) suffice on 1-hop worlds",
         fontsize=8.3, fontweight="bold", color="#065f46",
         bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#059669", lw=0.9))

ax1.set_title("A. 1-Hop Synthetic World (t = 1100 Post-Switch, 30 Seeds)")
ax1.set_xlabel("Iteration Steps (K)")
ax1.set_ylabel("Recall@8 (Higher is Better)")
ax1.set_xticks(x_idx)
ax1.set_xticklabels(x_labels)
ax1.set_ylim(-0.04, 1.05)
ax1.grid(True, alpha=0.28, linestyle="--")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, framealpha=0.96, ncol=2)

# --- Panel B: Part B (Sparse 2-hop transitive world, t=1100 post-switch) ---
pb = data["part_b_sparse_2hop"]
leg_b = [pb["legacy_unstable_k_sweep"][f"K={k}"]["1100"]["recall_at_6"] for k in ks]
leg_stale = [pb["legacy_unstable_k_sweep"][f"K={k}"]["1100"]["stale_intrusion_rate_top6"] for k in ks]
ppr35_b = [pb["convergent_ppr"]["alpha=0.35"]["k_sweep"][f"K={k}"]["1100"]["recall_at_6"] for k in ks]
ppr55_b = [pb["convergent_ppr"]["alpha=0.55"]["k_sweep"][f"K={k}"]["1100"]["recall_at_6"] for k in ks]
ppr75_b = [pb["convergent_ppr"]["alpha=0.75"]["k_sweep"][f"K={k}"]["1100"]["recall_at_6"] for k in ks]
b_1hop_2 = pb["baselines"]["1hop_symnorm"]["1100"]["recall_at_6"]

ax2.plot(x_idx, leg_b, marker="X", lw=2.6, ms=7.5, color="#dc2626", ls="--", label="Legacy Euler v0.7.0 (rho=1.015, UNSTABLE)")
ax2.plot(x_idx, ppr55_b, marker="s", lw=2.5, ms=6.5, color="#7c3aed", label="Convergent PPR alpha=0.55 (r@6=0.956)")
ax2.plot(x_idx, ppr35_b, marker="o", lw=2.0, ms=6, color="#2563eb", label="Convergent PPR alpha=0.35 (r@6=0.922)")
ax2.plot(x_idx, ppr75_b, marker="^", lw=1.9, ms=6, color="#0ea5e9", ls="-.", label="Convergent PPR alpha=0.75 (r@6=0.967)")
ax2.axhline(b_1hop_2, color="#059669", ls=":", lw=2.1, label="1-Hop SymNorm/CondNorm Cap (0.500)")
ax2.plot(x_idx, leg_stale, marker="d", lw=1.8, ms=5.8, color="#f97316", ls=":", label="Legacy Stale Goal-0 Leak (peaks 0.317)")

ax2.annotate("Monotonic convergence to V*\n(r@6 = 0.956, hop2 = 0.911)", xy=(6, ppr55_b[-1]), xytext=(2.8, 0.72),
             arrowprops=dict(arrowstyle="->", color="#5b21b6", lw=1.7),
             fontsize=8.8, fontweight="bold", color="#4c1d95",
             bbox=dict(boxstyle="round,pad=0.32", fc="#f5f3ff", ec="#7c3aed", lw=1.1))

ax2.annotate("Unstable divergence:\n0.317 stale leak (K=100)\n& collapse to 0.133 (K=200)", xy=(6, leg_b[-1]), xytext=(0.45, 0.16),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.7),
             fontsize=8.8, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.32", fc="#fef2f2", ec="#dc2626", lw=1.1))

ax2.set_title("B. Sparse 2-Hop Transitive World (t = 1100 Post-Switch, 30 Seeds)")
ax2.set_xlabel("Iteration Steps (K)")
ax2.set_ylabel("Recall@6 / Stale Intrusion Rate")
ax2.set_xticks(x_idx)
ax2.set_xticklabels(x_labels)
ax2.set_ylim(-0.04, 1.08)
ax2.grid(True, alpha=0.28, linestyle="--")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, framealpha=0.96, ncol=2)

fig.suptitle("Mathematical Stabilization of Goal-Conditioned Setpoint Readout (v0.7.0 Unstable Euler vs. v1.0.0 Convergent PPR)",
             fontsize=13.0, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.04, 1, 0.94])
out = ROOT / "paper/figure2_setpoint_convergence.png"
plt.savefig(out, dpi=300)
print("Saved:", out)
