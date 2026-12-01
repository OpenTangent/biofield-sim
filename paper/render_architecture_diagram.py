import os
from PIL import Image, ImageDraw, ImageFont

WIDTH = 2400
HEIGHT = 1520
BG_COLOR = (255, 255, 255)

img = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
draw = ImageDraw.Draw(img)

dejavu_dir = "/usr/share/fonts/truetype/dejavu"
lib_dir = "/usr/share/fonts/truetype/liberation"

header_font = ImageFont.truetype(os.path.join(dejavu_dir, "DejaVuSans-Bold.ttf"), 37)
section_font = ImageFont.truetype(os.path.join(dejavu_dir, "DejaVuSans-Bold.ttf"), 28)
title_font = ImageFont.truetype(os.path.join(dejavu_dir, "DejaVuSans-Bold.ttf"), 27)
subtitle_font = ImageFont.truetype(os.path.join(dejavu_dir, "DejaVuSans-Bold.ttf"), 21)
eq_font = ImageFont.truetype(os.path.join(dejavu_dir, "DejaVuSans-Bold.ttf"), 24)
body_font = ImageFont.truetype(os.path.join(dejavu_dir, "DejaVuSans.ttf"), 20)
small_font = ImageFont.truetype(os.path.join(dejavu_dir, "DejaVuSans.ttf"), 19)
badge_font = ImageFont.truetype(os.path.join(dejavu_dir, "DejaVuSans-Bold.ttf"), 19)
italic_font = ImageFont.truetype(os.path.join(lib_dir, "LiberationSans-Italic.ttf"), 21)


def rbox(bbox, fill, outline, width=3, radius=18):
    draw.rounded_rectangle(bbox, radius=radius, fill=fill, outline=outline, width=width)


def arrow_right(x1, y, x2, color="#475569", w=4, s=13):
    draw.line([(x1, y), (x2 - s, y)], fill=color, width=w)
    draw.polygon([(x2, y), (x2 - s * 1.4, y - s), (x2 - s * 1.4, y + s)], fill=color)


# Title Banner
draw.text((WIDTH // 2, 46), "Morphological Memory v1.0.0: Empirical Scope, Evaluated Pipeline & Deferred Proposals",
          font=header_font, fill="#0f172a", anchor="mm")
draw.text((WIDTH // 2, 88), "Explicit separation of evaluated software mechanisms (§§6.4, 6.6–6.9), retired biological substrates (§§6.1–6.3), and untested future proposals",
          font=italic_font, fill="#475569", anchor="mm")

# ZONE 1: EMPIRICALLY EVALUATED PIPELINE (Top Main Container)
rbox((55, 122, 2345, 920), fill="#f8fafc", outline="#1d4ed8", width=4, radius=24)
rbox((85, 142, 775, 188), fill="#1d4ed8", outline="#1d4ed8", width=1, radius=10)
draw.text((430, 165), "EMPIRICALLY EVALUATED IN v1.0.0 (SECTIONS 6.4, 6.6–6.9)", font=badge_font, fill="#ffffff", anchor="mm")

# Box A: Hybrid Lexical-Dense Retrieval (WP1 + WP2)
rbox((85, 212, 790, 540), fill="#eff6ff", outline="#2563eb", width=3)
draw.text((437, 248), "1. Hybrid Retrieval Layer (Arm B1)", font=title_font, fill="#1e3a8a", anchor="mm")
draw.text((437, 282), "SQLite FTS5 BM25 + 384-d Dense Equal RRF (WP1–WP2)", font=subtitle_font, fill="#2563eb", anchor="mm")
lines_a = [
    "• Zero-dependency FTS5 BM25 + all-MiniLM-L6-v2",
    "  dense embeddings fused via equal RRF (k = 60).",
    "• Query-centred 450-char snippet windows preserve",
    "  session headers & cut wasted pagination.",
    "• LongMemEval n=186 (gpt-4o): +9.14 pp over B0",
    "  (79.0% vs 69.9%, Holm-3 p=.023); v2.1 n=150: +9.33 pp.",
    "• Unit cost: −16.5% Gemini, −19.6% Haiku vs B0."
]
for i, ln in enumerate(lines_a):
    draw.text((108, 322 + i * 31), ln, font=body_font, fill="#1e293b", anchor="lm")

# Arrow A -> B
arrow_right(790, 376, 848, color="#2563eb", w=4)

# Box B: Reactive Turn-0 Partial-Hint Priming (WP5)
rbox((848, 212, 1553, 540), fill="#eef2ff", outline="#4f46e5", width=3)
draw.text((1200, 248), "2. Turn-0 Partial-Hint Priming (WP5)", font=title_font, fill="#312e81", anchor="mm")
draw.text((1200, 282), "Reactive Query-Conditioned Pre-Fetch (NOT Bioelectric)", font=subtitle_font, fill="#4f46e5", anchor="mm")
lines_b = [
    "• Dual silence gate (sim ≥ 0.45 or sim ≥ 0.35 + kw)",
    "  injects partial hint into Turn-0 user message.",
    "• 100% intra-arm KV-cache invariant; v2.1 header",
    "  warns against premature satisfaction on updates.",
    "• LongMemEval Arm A (bundled wake-up 182/186):",
    "  +1.08 pp (p=.84), −14.1% calls (Holm-5 p=.00016),",
    "  +6.8% Gemini USD (Holm-5 p=.0002), Haiku parity."
]
for i, ln in enumerate(lines_b):
    draw.text((870, 322 + i * 31), ln, font=body_font, fill="#1e293b", anchor="lm")

# Arrow B -> C
arrow_right(1553, 376, 1611, color="#4f46e5", w=4)

# Box C: Decay-Weighted Graph & Convergent PPR Readout (v1.0.0)
rbox((1611, 212, 2315, 540), fill="#faf5ff", outline="#7c3aed", width=3)
draw.text((1963, 248), "3. Co-Activation Graph & Convergent PPR", font=title_font, fill="#4c1d95", anchor="mm")
draw.text((1963, 282), "Exponential Decay + Lyapunov-Stable Label Prop.", font=subtitle_font, fill="#7c3aed", anchor="mm")
lines_c = [
    "• Hebbian co-activation with exponential decay",
    "  (λ = 0.002/min; distinct from ACT-R power-law).",
    "• Strict contraction: α = ℓ/(γ+δ) = 0.55 < 1 (ρ=.971).",
    "• Synthetic 2-hop: r@6 = 0.956 vs 0.500 1-hop cap.",
    "• Wipe-20 2×2 Factorial (Haiku, n=20×4=80):",
    "  PPR cuts calls (−0.725, Holm-12 p=.0087); Priming",
    "  cuts clean lat (−1.23s, p=.031); Both = 100% 6/6."
]
for i, ln in enumerate(lines_c):
    draw.text((1633, 322 + i * 31), ln, font=body_font, fill="#1e293b", anchor="lm")

# Bottom summary bar inside Zone 1: Operational Control & Ceiling Context
rbox((85, 570, 2315, 892), fill="#ffffff", outline="#94a3b8", width=2)
draw.text((1200, 604), "Convergent Steady-State Readout & Matched-Denominator Empirical Controls (v1.0.0)",
          font=section_font, fill="#0f172a", anchor="mm")

# Left sub-card: Equation
rbox((115, 634, 1145, 868), fill="#f5f3ff", outline="#8b5cf6", width=2)
draw.text((630, 666), "Repaired Contractive Readout (Zhou et al. 2003 / Symmetric PPR)", font=subtitle_font, fill="#5b21b6", anchor="mm")
draw.text((630, 712), "V* = (I − α G)⁻¹ b,     α = ℓ / (γ + δ) < 1", font=eq_font, fill="#1e1b4b", anchor="mm")
draw.text((630, 754), "b = [γ / (γ + δ)] V_target,   ‖V*‖₂ ≤ ‖b‖₂ / (1 − α),   ρ(M) < 1", font=body_font, fill="#312e81", anchor="mm")
draw.text((630, 796), "Eliminates v0.7.0 supercritical Euler instability (ℓ = 0.8, ρ(M) = 1.015 > 1).", font=small_font, fill="#334155", anchor="mm")
draw.text((630, 830), "Multi-hop diffusion justified only on multi-hop transitive graphs (§6.4).", font=small_font, fill="#334155", anchor="mm")

# Right sub-card: Fair Controls & Matched Ceilings
rbox((1175, 634, 2285, 868), fill="#ecfdf5", outline="#059669", width=2)
draw.text((1730, 666), "Matched-Denominator Ceilings & Factorial Controls (974 Live Trials)", font=subtitle_font, fill="#065f46", anchor="mm")
ctrl_lines = [
    "• Exact rep30 (Gemini, n=30): Full-Context 86.7% ($0.167 cold / $0.0189 @95% /",
    "  $0.0111 @100%) vs matched Gemini Arm A 83.3% / Arm B1 80.0% ($0.016–$0.018).",
    "• Exact heldout_60 (Gemini, n=60): Oracle 90.0% ($0.010, 3-sent prompt) vs",
    "  matched Gemini Arm A 81.7% / Arm B1 80.0% (8.3–10.0 pp retrieval headroom).",
    "• Wipe-20 3-Arm (120 trials) + 2×2 Factorial (80 trials): 0/200 stale adoptions;",
    "  PPR-alone had 3/20 zero-tool skips (4/6), eliminated by PPR + Prime (20/20 6/6)."
]
for i, ln in enumerate(ctrl_lines):
    draw.text((1198, 704 + i * 27), ln, font=small_font, fill="#1e293b", anchor="lm")

# ZONE 2 (Bottom Left): RETIRED / FALSIFIED MECHANISMS
rbox((55, 956, 1145, 1474), fill="#fef2f2", outline="#dc2626", width=3, radius=20)
rbox((85, 978, 660, 1024), fill="#dc2626", outline="#dc2626", width=1, radius=10)
draw.text((372, 1001), "FALSIFIED & RETIRED IN v1.0.0 (SECTIONS 6.1–6.4)", font=badge_font, fill="#ffffff", anchor="mm")

ret_items = [
    ("1. Continuous FHN & Physarum Reservoirs (§§6.1–6.2)",
     "81-config validation/test grid: matched ESN beats tuned FHN & Physarum",
     "by 3.5× on MC (9.74 vs 2.74 / 0.02) and 37% on NARMA-10 (0.485 vs 0.772)."),
    ("2. Literal Physarum Competitive Flux Pruning (§6.3)",
     "Tero et al. (2010) flow rule over-prunes multi-constraint sets (recall@8",
     "= 0.22 vs 0.61 Hebbian decay); withdrawn from operational write rules."),
    ("3. Supercritical Unstable Setpoint Euler (v0.7.0, §6.4)",
     "Legacy ℓ = 0.8 > γ + δ = 0.65 gave ρ(M) = 1.015 > 1, collapsing to",
     "recall = 0.004 (1-hop) / 0.133 (2-hop) at K = 200; replaced by convergent PPR.")
]
y0 = 1058
for head, l1, l2 in ret_items:
    draw.text((88, y0), head, font=subtitle_font, fill="#991b1b", anchor="lm")
    draw.text((104, y0 + 32), l1, font=body_font, fill="#334155", anchor="lm")
    draw.text((104, y0 + 62), l2, font=body_font, fill="#334155", anchor="lm")
    y0 += 134

# ZONE 3 (Bottom Right): DEFERRED / UNTESTED PROPOSALS (FUTURE SCOPE)
rbox((1185, 956, 2345, 1474), fill="#fffbeb", outline="#d97706", width=3, radius=20)
rbox((1215, 978, 1875, 1024), fill="#d97706", outline="#d97706", width=1, radius=10)
draw.text((1545, 1001), "DEFERRED / UNTESTED PROPOSALS (FUTURE SCOPE ONLY)", font=badge_font, fill="#ffffff", anchor="mm")

fut_items = [
    ("1. Filesystem as Extended Phenotype (Stigmergy)",
     "Clark & Chalmers external artifacts & Reid et al. avoidance trail analogy.",
     "Design concept only; no controlled filesystem-stigmergy ablation run."),
    ("2. Topological Gating & Dual-Rate Homeostasis",
     "Gap-junction wing compartmentalisation & protected λ_core = 0 channel.",
     "Implemented in Open Amity scaffolding, not isolated in controlled ablations."),
    ("3. Scale, External SOTA Baselines, & Explicit Caching",
     "Large-scale (10³–10⁵ drawer) organic graphs, Anthropic cache_control,",
     "and matched Zep / Mem0 / HippoRAG 2 runs on our 213 locked reserve items.")
]
y0 = 1058
for head, l1, l2 in fut_items:
    draw.text((1218, y0), head, font=subtitle_font, fill="#92400e", anchor="lm")
    draw.text((1234, y0 + 32), l1, font=body_font, fill="#334155", anchor="lm")
    draw.text((1234, y0 + 62), l2, font=body_font, fill="#334155", anchor="lm")
    y0 += 134

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figure1_architecture.png")
img.save(out, "PNG", dpi=(300, 300))
print("Saved:", out)
