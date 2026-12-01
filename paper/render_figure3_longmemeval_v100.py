import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
ms = json.loads((ROOT / "eval_live/v100_master_stats.json").read_text())
fco = json.loads((ROOT / "eval_live/heldout_v2_1/fullcontext_oracle_summary.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "legend.fontsize": 8.1,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.9), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]})
fig.patch.set_facecolor("white")

# --- Panel A: Zero-Pseudoreplication n=186 Accuracy across Disjoint Slices + Matched Gemini Ceilings ---
groups = [
    ("Held-out 36\n(Gemini v2.0)", ms["slices"]["heldout_36"]),
    ("Held-out 60\n(Gemini v2.1)", ms["slices"]["heldout_60"]),
    ("Wave-2 60\n(Gemini v2.1)", ms["slices"]["wave2_gemini60"]),
    ("Wave-2 30\n(Haiku v2.1)", ms["slices"]["wave2_haiku30_disjoint"]),
    ("POOLED\n(n=186, 0 ovlp)", ms["aggregates"]["pooled_disjoint_n186"]),
]

x = np.arange(len(groups))
w = 0.255
c_b0, c_b1, c_a = "#94a3b8", "#2563eb", "#7c3aed"

for arm, col, lbl, offset, txt_col in [
    ("arm_b0", c_b0, "Arm B0 (Dense-Only Base)", -w, "#0f172a"),
    ("arm_b1", c_b1, "Arm B1 (Hybrid RRF + Snippets)", 0.0, "#ffffff"),
    ("arm_a",  c_a,  "Arm A (Bundled v2.1 Wake-Up + Priming)", +w, "#ffffff"),
]:
    vals = [g[1]["arms"][arm]["pct"] for g in groups]
    lo = [g[1]["arms"][arm]["pct"] - g[1]["arms"][arm]["wilson_ci95"][0] for g in groups]
    hi = [g[1]["arms"][arm]["wilson_ci95"][1] - g[1]["arms"][arm]["pct"] for g in groups]
    bars = ax1.bar(x + offset, vals, width=w, color=col, edgecolor="#1e293b", linewidth=0.7,
                   yerr=[lo, hi], capsize=2.8, error_kw=dict(ecolor="#334155", lw=1.0), label=lbl)
    for b, v in zip(bars, vals):
        y_pos = min(v - 9.0, 41.0) if v > 55 else v / 2.0
        ax1.text(b.get_x() + b.get_width() / 2, y_pos, f"{v:.1f}%", ha="center", va="center",
                 fontsize=7.6, fontweight="bold", color=txt_col, rotation=90)

# Strictly scope Gemini ceilings to matched Held-out 60 / rep30 slice (x = 1)
oracle_pct = fco["oracle_n60"]["pct"]
fc_pct = fco["full_context_n30_rep30"]["pct"]
ax1.plot([0.54, 1.46], [oracle_pct, oracle_pct], color="#059669", ls="--", lw=2.2,
         label=f"Oracle Ceiling — matched Gemini h60 (n=60: {oracle_pct:.1f}%)")
ax1.plot([0.54, 1.46], [fc_pct, fc_pct], color="#d97706", ls="-.", lw=2.2,
         label=f"Full-Context Ceiling — matched Gemini rep30 (n=30: {fc_pct:.1f}%)")
ax1.text(1.0, oracle_pct + 2.0, "Oracle 90.0% (h60)", ha="center", va="bottom",
         fontsize=7.4, fontweight="bold", color="#065f46",
         bbox=dict(boxstyle="round,pad=0.16", fc="#ecfdf5", ec="#059669", lw=0.7))
ax1.annotate("Full-Ctx 86.7%\n(rep30 Gemini)", xy=(1.46, fc_pct), xytext=(2.15, 96.5),
             ha="center", va="center", fontsize=7.3, fontweight="bold", color="#b45309",
             arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2, connectionstyle="arc3,rad=0.12"),
             bbox=dict(boxstyle="round,pad=0.18", fc="#fffbeb", ec="#d97706", lw=0.7))

# Highlight Pooled Disjoint zone
ax1.axvspan(3.52, 4.48, color="#f5f3ff", alpha=0.55, zorder=0)

# Clean multi-line banner strictly inside Panel A axes bounds
ax1.text(0.50, 0.975,
         "Pooled n=186 (Holm-3): B1 vs B0 +9.14 pp (p=.023*)  |  A vs B1 +1.08 pp (p=.839, null)\n"
         "Clean v2.1 Subtotal (n=150): B1 vs B0 +9.33 pp (p=.040*)  |  A vs B1 +1.34 pp (p=.815, null)",
         transform=ax1.transAxes, ha="center", va="top", fontsize=7.8, fontweight="bold", color="#3b0764",
         bbox=dict(boxstyle="round,pad=0.32", fc="#ffffff", ec="#7c3aed", lw=1.0))

ax1.set_title("A. Zero-Pseudoreplication LongMemEval Accuracy (gpt-4o-2024-08-06, Custom JSON Rubric)")
ax1.set_xticks(x)
ax1.set_xticklabels([g[0] for g in groups], fontsize=8.6)
ax1.set_ylabel("Accuracy (% with Wilson 95% CI)")
ax1.set_ylim(0, 118)
ax1.set_xlim(-0.55, 4.55)
ax1.grid(axis="y", alpha=0.25, linestyle="--")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, framealpha=0.96, ncol=2)

# --- Panel B: Honest Efficiency & Cost Trade-Off Frontier (Bundled Arm A vs Arm B1) ---
g156 = ms["aggregates"]["gemini_disjoint_n156"]["arms"]
h30  = ms["slices"]["wave2_haiku30_disjoint"]["arms"]

cats_b = ["Gemini Disjoint\n(n = 156)", "Haiku Disjoint\n(n = 30, 0 cache_ctrl)"]
xb = np.arange(len(cats_b))
wb = 0.24

for arm, col, lbl, offset in [
    ("arm_b0", c_b0, "Arm B0", -wb),
    ("arm_b1", c_b1, "Arm B1", 0.0),
    ("arm_a",  c_a,  "Arm A (Bundled)", +wb),
]:
    calls = [g156[arm]["mean_tool_calls"], h30[arm]["mean_tool_calls"]]
    costs = [g156[arm]["mean_cost_usd"], h30[arm]["mean_cost_usd"]]
    lats  = [g156[arm]["mean_wall_s"], h30[arm]["mean_wall_s"]]
    bars = ax2.bar(xb + offset, calls, width=wb, color=col, edgecolor="#1e293b", lw=0.7, label=lbl)
    for idx, (b, c, usd, lt) in enumerate(zip(bars, calls, costs, lats)):
        ax2.text(b.get_x() + b.get_width() / 2, c + 0.06, f"{c:.2f}\ncalls", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color="#0f172a")
        usd_str = f"${usd:.5f}" if idx == 1 else f"${usd:.4f}"
        ax2.text(b.get_x() + b.get_width() / 2, c / 2, f"{usd_str}\n{lt:.1f}s", ha="center", va="center",
                 fontsize=6.9 if idx == 1 else 7.3, fontweight="bold", color="white" if arm != "arm_b0" else "#0f172a")

# Clean callout boxes well within Panel B borders (Holm-5 and raw p explicitly separated)
ax2.text(0.0, 4.42,
         "Gemini A vs B1 (n=156):\n−11.9% calls (Holm-5 p=.0047*)\n+6.8% USD (Holm-5 p=.0002*)\n(+21.3% rtok; lat p=.616 ns)",
         ha="center", va="top", fontsize=7.6, color="#1e293b",
         bbox=dict(boxstyle="round,pad=0.30", fc="#fef3c7", ec="#d97706", lw=1.0))

ax2.text(1.0, 4.42,
         "Haiku A vs B1 (n=30):\n−25.4% calls (Holm-5 p=.0125*)\n−11.5% lat (raw .015 / Holm-5 .061)\n−0.8% USD (Holm-5 p=.758, parity)",
         ha="center", va="top", fontsize=7.6, color="#1e293b",
         bbox=dict(boxstyle="round,pad=0.30", fc="#ecfdf5", ec="#059669", lw=1.0))

ax2.text(0.50, 0.975,
         "Gemini Ceilings: Full-Context $0.1667 cold ($0.0189 @95% / $0.0111 @100%)\nOracle $0.0104 (3-sentence prompt)  |  Arm A wake-up fired on 182/186 (97.9%)",
         transform=ax2.transAxes, parse_math=False,
         ha="center", va="top", fontsize=7.4, fontweight="bold", color="#334155",
         bbox=dict(boxstyle="round,pad=0.28", fc="#f1f5f9", ec="#94a3b8", lw=0.9))

ax2.set_title("B. Retrieval Calls, Latency & Unit Cost Trade-Off (A vs. B1)")
ax2.set_xticks(xb)
ax2.set_xticklabels(cats_b, fontsize=9.0)
ax2.set_ylabel("Mean Retrieval Tool Calls / Query")
ax2.set_ylim(0, 5.45)
ax2.set_xlim(-0.55, 1.55)
ax2.grid(axis="y", alpha=0.25, linestyle="--")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, framealpha=0.96, ncol=3)

fig.suptitle("LongMemEval Confirmatory Ablation (v1.0.0): Strictly Disjoint n = 186 Questions (558 Live Trials, 213 Reserve Untouched)",
             fontsize=12.4, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.94])
out = ROOT / "paper/figure3_longmemeval_v100.png"
plt.savefig(out, dpi=300)
print("Saved:", out)
