import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
audit = json.loads((ROOT / "eval_live/live_wipe_v2_20/wipe20_gpt4o_external_audit.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.8,
})

fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.4), dpi=300)
fig.patch.set_facecolor("white")

vendors = [
    ("Gemini 4 Hydrogen\n(n = 20 indep.)", audit["gemini_all_n20"]["arm_stats"]),
    ("Claude Haiku 5.5\n(n = 20 indep.)", audit["haiku_all_n20"]["arm_stats"]),
]
x = np.arange(len(vendors))
w = 0.24
arms = [
    ("arm_b1", "#2563eb", "Arm B1: Hybrid RRF"),
    ("arm_b2", "#059669", "Arm B2: SQLite Access Log (Fair Control)"),
    ("arm_a",  "#7c3aed", "Arm A: Convergent PPR (alpha=0.55)"),
]

# Panel 1: Mean Retrieval Calls
ax = axes[0]
for i, (arm, col, lbl) in enumerate(arms):
    vals = [v[1][arm]["mean_retrieval_calls"] for v in vendors]
    bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="#1e293b", lw=0.7, label=lbl)
    for b, val in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.06, f"{val:.2f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
ax.set_title("A. Post-Wipe Retrieval Calls")
ax.set_xticks(x); ax.set_xticklabels([v[0] for v in vendors], fontsize=9)
ax.set_ylabel("Mean Retrieval Calls / Wipe")
ax.set_ylim(0, 3.6)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.text(0.0, 3.16, "Gemini A vs B1/B2: -6.0%\n(ns, Holm p=1.0)", ha="center", fontsize=7.6,
        color="#1e293b", bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#94a3b8", lw=0.9))
ax.text(1.0, 3.16, "Haiku A vs B1: -34.0% (n=20)\n-27.1% (n=18); Holm p=.081/.247", ha="center", fontsize=7.5, fontweight="bold",
        color="#4c1d95", bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#7c3aed", lw=0.9))

# Panel 2: Mean Wall-Clock Latency (s)
ax = axes[1]
for i, (arm, col, lbl) in enumerate(arms):
    vals = [v[1][arm]["mean_wall_s"] for v in vendors]
    bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="#1e293b", lw=0.7)
    for b, val in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.18, f"{val:.2f}s", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
ax.set_title("B. Post-Wipe Wall-Clock Latency")
ax.set_xticks(x); ax.set_xticklabels([v[0] for v in vendors], fontsize=9)
ax.set_ylabel("Mean Resumption Latency (s)")
ax.set_ylim(0, 13.2)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.text(0.0, 11.7, "Gemini A vs B1: -6.6%\n(raw p=.041, Holm p=.414)", ha="center", fontsize=7.6,
        color="#1e293b", bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#94a3b8", lw=0.9))
ax.text(1.0, 11.7, "Haiku A vs B1: -22.4% (Holm p=.0048*)\nn=18 complete: -19.1% (Holm p=.0157*)", ha="center", fontsize=7.4, fontweight="bold",
        color="#4c1d95", bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#7c3aed", lw=1.1))

# Panel 3: Prompt Tokens (k) + Unit Cost & Independent GPT-4o Fidelity Annotations
ax = axes[2]
for i, (arm, col, lbl) in enumerate(arms):
    vals = [v[1][arm]["mean_prompt_tokens"] / 1000.0 for v in vendors]
    costs = [v[1][arm]["mean_cost_usd"] for v in vendors]
    fcs = [v[1][arm]["mean_fc_pct"] for v in vendors]
    bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="#1e293b", lw=0.7)
    for b, val, usd, fc in zip(bars, vals, costs, fcs):
        fc_str = "100%" if abs(fc - 100.0) < 0.05 else f"{fc:.1f}%"
        ax.text(b.get_x() + b.get_width() / 2, val + 0.55, f"{val:.1f}k", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax.text(b.get_x() + b.get_width() / 2, val / 2, f"${usd:.4f}\nFC {fc_str}", ha="center", va="center",
                fontsize=7.1, fontweight="bold", color="white")
ax.set_title("C. Prompt Tokens (k), Cost & GPT-4o Fidelity")
ax.set_xticks(x); ax.set_xticklabels([v[0] for v in vendors], fontsize=9)
ax.set_ylabel("Mean Prompt Tokens (Thousands)")
ax.set_ylim(0, 41.5)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.text(0.0, 37.0, "Gemini: +8.6% ptok vs B1\n(Holm p=.0048*); A vs B2 ns", ha="center", fontsize=7.5,
        color="#92400e", bbox=dict(boxstyle="round,pad=0.25", fc="#fef3c7", ec="#d97706", lw=0.9))
ax.text(1.0, 37.0, "Haiku: -21.1% ptok (n=20), -16.4% (n=18)\nA vs B2 ns (0 cache_control hdrs)", ha="center", fontsize=7.3,
        color="#1e293b", bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#059669", lw=0.9))

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.01), fontsize=9.2)
fig.suptitle("Live Conflicting-Goal Wipe-Resumption (Wipe-20: 120 Trials; Blinded External gpt-4o-2024-08-06 Audit: 0/120 Stale Adoptions)",
             fontsize=11.3, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.09, 1, 0.93])
out = ROOT / "paper/figure4_wipe20_live.png"
plt.savefig(out, dpi=300)
print("Saved:", out)
