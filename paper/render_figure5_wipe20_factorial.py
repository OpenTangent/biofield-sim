import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
fac = json.loads((ROOT / "eval_live/live_wipe_v2_20/wipe20_factorial_haiku55_factorial_gpt4o_audit.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
})

fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.4), dpi=300)
fig.patch.set_facecolor("white")

arm_keys = ["arm_b1", "arm_a_ppr", "arm_a_prime", "arm_a_both"]
arm_labels = [
    "Arm B1\n(PPR−, Prime−)",
    "PPR-Only\n(PPR+, Prime−)",
    "Prime-Only\n(PPR−, Prime+)",
    "PPR + Prime\n(PPR+, Prime+)",
]
arm_colors = ["#2563eb", "#0ea5e9", "#059669", "#7c3aed"]

n20 = fac["all_n20"]["arm_stats"]
n19 = fac["excl_exogenous_empty_sensitivity"]["arm_stats"]
n17 = fac["all_6of6_sensitivity"]["arm_stats"]
pw20 = fac["all_n20"]["pairwise_contrasts"]
fx20 = fac["all_n20"]["factorial_2x2_effects"]
fx17 = fac["all_6of6_sensitivity"]["factorial_2x2_effects"]

x = np.arange(len(arm_keys))

# =============================================================================
# Panel A: Blind gpt-4o 6/6 Perfect Recall & Zero-Tool Premature-Satisfaction Failures
# =============================================================================
ax = axes[0, 0]
fc_n20 = [n20[k]["mean_fc_pct"] for k in arm_keys]
perf_n20 = [n20[k]["perfect_6of6"] for k in arm_keys]
zt_n20 = [n20[k]["zero_tool_count"] for k in arm_keys]

bars = ax.bar(x, fc_n20, width=0.52, color=arm_colors, edgecolor="#1e293b", lw=0.8)
for idx, (b, fc, p6, zt) in enumerate(zip(bars, fc_n20, perf_n20, zt_n20)):
    ax.text(b.get_x() + b.get_width() / 2, fc + 0.9, f"{fc:.1f}%\n({p6}/20 6/6)",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f172a")
    if idx == 1:
        ax.text(b.get_x() + b.get_width() / 2, 76.0, "3/20 zero-tool\npremature skips\n(sc_02,07,19: 4/6)",
                ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626", lw=1.0))
    elif idx == 2:
        ax.text(b.get_x() + b.get_width() / 2, 76.0, "1 exog. empty\n(sc_07: 0/6)\n19/19 on n=19",
                ha="center", va="center", fontsize=7.2, fontweight="bold", color="#065f46",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#059669", lw=0.9))
    elif idx == 3:
        ax.text(b.get_x() + b.get_width() / 2, 76.0, "0 zero-tool\n0 stale\n20/20 perfect!",
                ha="center", va="center", fontsize=7.4, fontweight="bold", color="#4c1d95",
                bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#7c3aed", lw=1.0))
    else:
        ax.text(b.get_x() + b.get_width() / 2, 76.0, "0 zero-tool\n0 stale\n(1 trunc. sc_19)",
                ha="center", va="center", fontsize=7.2, color="#1e3a8a",
                bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#2563eb", lw=0.9))

ax.set_title("A. Blind gpt-4o Constraint Fidelity & Tool-Skipping Failures (n = 20)")
ax.set_xticks(x); ax.set_xticklabels(arm_labels, fontsize=8.4)
ax.set_ylabel("Mean Constraint Fidelity Fc (%)")
ax.set_ylim(60, 113)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.text(0.50, 0.96, "0/80 stale adoptions  |  20/20 byte-identical sys_hash parity  |  80/80 KV-cache invariant",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.5, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.24", fc="#f8fafc", ec="#94a3b8", lw=0.8))

# =============================================================================
# Panel B: Retrieval Calls (All n=20 vs Clean All-6/6 n=17)
# =============================================================================
ax = axes[0, 1]
w = 0.34
c20 = [n20[k]["mean_retrieval_calls"] for k in arm_keys]
c17 = [n17[k]["mean_retrieval_calls"] for k in arm_keys]

b1 = ax.bar(x - w / 2, c20, width=w, color=arm_colors, edgecolor="#1e293b", lw=0.8, label="ITT All Scenarios (n = 20)")
b2 = ax.bar(x + w / 2, c17, width=w, color=arm_colors, edgecolor="#1e293b", lw=0.8, alpha=0.48, hatch="//",
            label="Per-Protocol All-6/6 (n = 17)")
for bar, val in zip(b1, c20):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.06, f"{val:.2f}", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#0f172a")
for bar, val in zip(b2, c17):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.06, f"{val:.2f}", ha="center", va="bottom",
            fontsize=7.8, color="#334155")

# Clean Holm-24 significance brackets
def bracket(ax_, x1, x2, y, text, col="#1e293b", x_text=None):
    ax_.plot([x1, x1, x2, x2], [y - 0.08, y, y, y - 0.08], color=col, lw=1.25)
    tx = (x1 + x2) / 2 if x_text is None else x_text
    ax_.text(tx, y + 0.04, text, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

bracket(ax, 0 - w / 2, 1 - w / 2, 3.05, "ppr vs B1: −41.5% (sign Holm-24 p=.030*)", "#0369a1", x_text=0.45)
bracket(ax, 0 - w / 2, 3 - w / 2, 3.55, "both vs B1: −35.9% (14/0/6; sign Holm-24 p=.0029**, n=17 p=.023*)", "#5b21b6")

ax.set_title("B. Post-Wipe Retrieval Calls (PPR Drives Call Reduction)")
ax.set_xticks(x); ax.set_xticklabels(arm_labels, fontsize=8.4)
ax.set_ylabel("Mean Retrieval Calls / Wipe")
ax.set_ylim(0, 4.45)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.96, fontsize=7.8)

# =============================================================================
# Panel C: Wall-Clock Latency (All n=20 vs Clean All-6/6 n=17 + Medians)
# =============================================================================
ax = axes[1, 0]
l20 = [n20[k]["mean_wall_s"] for k in arm_keys]
l17 = [n17[k]["mean_wall_s"] for k in arm_keys]
m17 = [n17[k]["median_wall_s"] for k in arm_keys]

b1 = ax.bar(x - w / 2, l20, width=w, color=arm_colors, edgecolor="#1e293b", lw=0.8, label="Mean Wall-Clock (ITT, n = 20)")
b2 = ax.bar(x + w / 2, l17, width=w, color=arm_colors, edgecolor="#1e293b", lw=0.8, alpha=0.48, hatch="//",
            label="Mean Wall-Clock (Per-Prot., n = 17)")
ax.scatter(x + w / 2, m17, marker="D", s=34, color="#f59e0b", edgecolor="#0f172a", zorder=6, label="Median (Per-Prot., n = 17)")

for bar, val in zip(b1, l20):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.18, f"{val:.2f}s", ha="center", va="bottom",
            fontsize=7.9, fontweight="bold", color="#0f172a")
for bar, val, med in zip(b2, l17, m17):
    y_txt = max(val, med) + 0.25 if med > val - 0.15 else val + 0.18
    ax.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{val:.2f}s", ha="center", va="bottom",
            fontsize=7.7, color="#334155")

ax.text(0.50, 0.96,
        "Latency Main Effects (Wilcoxon Holm-12):\n"
        "Turn-0 Priming: Per-Prot. n=17 −1.23s (p=.031*) | ITT n=20 −1.13s (raw .009 / Holm .066)\n"
        "Convergent PPR: Per-Prot. n=17 −0.27s (p=.674 ns) | ITT n=20 −0.49s (p=.382 ns)",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.0, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ecfdf5", ec="#059669", lw=1.0))

ax.set_title("C. Wall-Clock Latency (Turn-0 Priming Drives Clean Latency Savings)")
ax.set_xticks(x); ax.set_xticklabels(arm_labels, fontsize=8.4)
ax.set_ylabel("Wall-Clock Latency (s)")
ax.set_ylim(0, 14.8)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.4)

# =============================================================================
# Panel D: Paired 2x2 Main Effects & Interaction (Uniform Wilcoxon Holm-12; Int = un-halved ΔΔ)
# =============================================================================
ax = axes[1, 1]

metrics_spec = [
    ("Retrieval Calls\n(ITT, n = 20)", "calls", fx20, n20["arm_b1"]["mean_retrieval_calls"],
     lambda v: f"{v:+.3f} calls" if abs(v) >= 0.5 else f"{v:+.2f} calls"),
    ("Prompt Tokens\n(ITT, n = 20)", "prompt_tokens", fx20, n20["arm_b1"]["mean_prompt_tokens"],
     lambda v: f"{v/1000:+.1f}k tok"),
    ("Unit Cost USD\n(ITT, n = 20)", "cost_usd", fx20, n20["arm_b1"]["mean_cost_usd"],
     lambda v: f"{v*1000:+.2f}m$"),
    ("Clean Latency\n(Per-Prot., n = 17)", "wall_s", fx17, n17["arm_b1"]["mean_wall_s"],
     lambda v: f"{v:+.2f} s"),
]

y_base = np.arange(len(metrics_spec))
h = 0.24
effect_specs = [
    ("main_ppr", "Main Effect: Convergent PPR", "#0ea5e9", +h),
    ("main_priming", "Main Effect: Turn-0 Priming", "#059669", 0.0),
    ("interaction_ppr_x_priming", "Interaction: PPR × Priming (un-halved ΔΔ, 2× Yates)", "#f59e0b", -h),
]

def sig_star_wilcoxon(e_dict):
    # Strictly uniform Wilcoxon Holm-12 across ALL metrics & bars (no silent test-switching)
    p_w = e_dict["p_wilcoxon_holm12"]
    if p_w < 0.01:
        return "**", p_w
    if p_w < 0.05:
        return "*", p_w
    return "", p_w

for ef_key, ef_lbl, col, dy in effect_specs:
    pct_vals = []
    annots = []
    for _, m_key, fx_src, b1_ref, fmt_fn in metrics_spec:
        e = fx_src[ef_key][m_key]
        raw_v = e["mean_effect"]
        pct_v = 100.0 * raw_v / b1_ref
        star, p_w = sig_star_wilcoxon(e)
        pct_vals.append(pct_v)
        p_txt = f"p={p_w:.3f}{star}" if p_w < 0.05 else "ns"
        annots.append(f"{fmt_fn(raw_v)} ({p_txt})")

    bars = ax.barh(y_base + dy, pct_vals, height=h * 0.88, color=col, edgecolor="#1e293b", lw=0.7, label=ef_lbl)
    for bar, pv, txt in zip(bars, pct_vals, annots):
        if pv < 0:
            ax.text(pv - 1.4, bar.get_y() + bar.get_height() / 2, txt,
                    ha="right", va="center", fontsize=7.1,
                    fontweight="bold" if "*" in txt else "normal", color="#0f172a")
        else:
            ax.text(pv + 1.4, bar.get_y() + bar.get_height() / 2, txt,
                    ha="left", va="center", fontsize=7.1,
                    fontweight="bold" if "*" in txt else "normal", color="#0f172a")

ax.axvline(0.0, color="#0f172a", lw=1.2)
ax.set_yticks(y_base)
ax.set_yticklabels([m[0] for m in metrics_spec], fontsize=8.2, fontweight="bold")
ax.set_ylim(4.20, -0.60)
ax.set_xlabel("Effect (% of Arm B1 Baseline; Neg = Savings; Int = un-halved ΔΔ, 2× Yates scale)", fontsize=8.4)
ax.set_title("D. Paired 2×2 Effects (Uniform Wilcoxon Holm-12; Int = un-halved ΔΔ)", fontsize=10.1)
ax.set_xlim(-70, 74)
ax.grid(axis="x", alpha=0.25, linestyle="--")
ax.legend(loc="lower center", ncol=1, frameon=True, framealpha=0.96, fontsize=7.1)

fig.suptitle("Wipe-20 Simultaneous Williams Latin-Square 2×2 Factorial Ablation (claude-haiku-5.5, 80 Live Trials, Blind gpt-4o Audit, $0.63 Spend)",
             fontsize=11.8, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0, 0.01, 1, 0.955])
out = ROOT / "paper/figure5_wipe20_factorial.png"
plt.savefig(out, dpi=300)
print("Saved:", out)
