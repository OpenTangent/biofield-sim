import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
audit = json.loads((ROOT / "eval_live/live_wipe_v2_20/wipe20_gpt4o_external_audit.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.6,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "legend.fontsize": 8.8,
})

fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.9), dpi=300)
fig.patch.set_facecolor("white")

cohorts = [
    ("Gemini\n(n = 20)", audit["gemini_all_n20"]["arm_stats"]),
    ("Haiku All\n(n = 20)", audit["haiku_all_n20"]["arm_stats"]),
    ("Haiku Excl. sc_07\n(n = 19)", audit["haiku_excl_exogenous_sc07_n19"]["arm_stats"]),
]
x = np.arange(len(cohorts))
w = 0.255
arms = [
    ("arm_b1", "#2563eb", "Arm B1: Hybrid RRF"),
    ("arm_b2", "#059669", "Arm B2: Scripted SQLite Access Log"),
    ("arm_a",  "#7c3aed", "Arm A: Bundled PPR + Turn-0 Priming"),
]

from decimal import Decimal, ROUND_HALF_UP

def fmt4(val):
    return str(Decimal(str(val)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))

# Panel A: Mean Retrieval Calls
ax = axes[0]
for i, (arm, col, lbl) in enumerate(arms):
    vals = [c[1][arm]["mean_retrieval_calls"] for c in cohorts]
    bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="#1e293b", lw=0.7, label=lbl)
    for b, val in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.06, f"{val:.2f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#0f172a")
ax.set_title("A. Post-Wipe Retrieval Calls")
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cohorts], fontsize=8.4)
ax.set_ylabel("Mean Retrieval Calls / Wipe")
ax.set_ylim(0, 4.15)
ax.set_xlim(-0.55, 2.55)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.text(0.50, 0.97,
        "Gemini A vs B1/B2: −6.0% (Holm-12 p=1.0)\n"
        "Haiku A vs B1: −34.0% (n=20), −31.4% (n=19)\n"
        "−27.1% (n=18); all Holm-12 ns; all A vs B2 ns",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.1, fontweight="bold", color="#3b0764",
        bbox=dict(boxstyle="round,pad=0.26", fc="#f5f3ff", ec="#7c3aed", lw=0.9))

# Panel B: Mean Wall-Clock Latency (s)
ax = axes[1]
for i, (arm, col, lbl) in enumerate(arms):
    vals = [c[1][arm]["mean_wall_s"] for c in cohorts]
    bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="#1e293b", lw=0.7)
    for b, val in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.18, f"{val:.1f}s", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#0f172a")
ax.set_title("B. Post-Wipe Wall-Clock Latency")
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cohorts], fontsize=8.4)
ax.set_ylabel("Mean Resumption Latency (s)")
ax.set_ylim(0, 15.6)
ax.set_xlim(-0.55, 2.55)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.text(0.50, 0.97,
        "Gemini A vs B1: −6.5% (raw .041 / Holm-12 .414)\n"
        "Haiku A vs B1 (Holm-12): −22.4% (n=20, p=.0048*)\n"
        "−20.3% (n=19, p=.0087*) | −19.1% (n=18, p=.0157*)",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.0, fontweight="bold", color="#3b0764",
        bbox=dict(boxstyle="round,pad=0.26", fc="#f5f3ff", ec="#7c3aed", lw=1.0))

# Panel C: Prompt Tokens (k) + Cost & Independent GPT-4o Fidelity (clean rotated vertical labels strictly inside bars!)
ax = axes[2]
for i, (arm, col, lbl) in enumerate(arms):
    vals = [c[1][arm]["mean_prompt_tokens"] / 1000.0 for c in cohorts]
    costs = [c[1][arm]["mean_cost_usd"] for c in cohorts]
    fcs = [c[1][arm]["mean_fc_pct"] for c in cohorts]
    bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="#1e293b", lw=0.7)
    for j, (b, val, usd, fc) in enumerate(zip(bars, vals, costs, fcs)):
        fc_str = "100%" if abs(fc - 100.0) < 0.05 else f"{fc:.1f}%"
        dx = -0.025 if (j == 0 and i == 1) else (+0.025 if (j == 0 and i == 2) else 0.0)
        ax.text(b.get_x() + b.get_width() / 2 + dx, val + 0.70, f"{val:.1f}k", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color="#0f172a")
        ax.text(b.get_x() + b.get_width() / 2, val * 0.50, f"${fmt4(usd)} | {fc_str}",
                ha="center", va="center", rotation=90,
                fontsize=6.8, fontweight="bold", color="white")
ax.set_title("C. Prompt Tokens (k), Cost & GPT-4o Fidelity")
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cohorts], fontsize=8.4)
ax.set_ylabel("Mean Prompt Tokens (Thousands)")
ax.set_ylim(0, 48.0)
ax.set_xlim(-0.55, 2.55)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.text(0.50, 0.97,
        "Gemini: +8.6% ptok vs B1 (Holm-12 p=.0048*)\n"
        "Haiku vs B1: −21.1% (n=20), −19.9% (n=19), −16.4% (n=18)\n"
        "(all Haiku & all A vs B2 ns; 0 cache_control hdrs)",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.0, fontweight="bold", color="#92400e",
        bbox=dict(boxstyle="round,pad=0.26", fc="#fef3c7", ec="#d97706", lw=0.9))

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.01), fontsize=9.0)
fig.suptitle("Original 3-Arm Wipe-Resumption (Wipe-20: 120 Trials; Blind External gpt-4o Audit: 0/120 Stale Adoptions, All A vs B2 Holm-12 Null)",
             fontsize=11.4, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.08, 1, 0.93])
out = ROOT / "paper/figure4_wipe20_live.png"
plt.savefig(out, dpi=300)
print("Saved:", out)
