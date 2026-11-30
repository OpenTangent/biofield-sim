import os
from PIL import Image, ImageDraw, ImageFont

WIDTH = 2400
HEIGHT = 1480
BG_COLOR = (255, 255, 255)

img = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
draw = ImageDraw.Draw(img)

font_dir = "/usr/share/fonts/truetype/liberation"
header_font = ImageFont.truetype(os.path.join(font_dir, "LiberationSans-Bold.ttf"), 40)
section_font = ImageFont.truetype(os.path.join(font_dir, "LiberationSans-Bold.ttf"), 30)
title_font = ImageFont.truetype(os.path.join(font_dir, "LiberationSans-Bold.ttf"), 30)
subtitle_font = ImageFont.truetype(os.path.join(font_dir, "LiberationSans-Bold.ttf"), 23)
body_font = ImageFont.truetype(os.path.join(font_dir, "LiberationSans-Regular.ttf"), 22)
badge_font = ImageFont.truetype(os.path.join(font_dir, "LiberationSans-Bold.ttf"), 20)
italic_font = ImageFont.truetype(os.path.join(font_dir, "LiberationSans-Italic.ttf"), 21)

def rbox(bbox, fill, outline, width=3, radius=18):
    draw.rounded_rectangle(bbox, radius=radius, fill=fill, outline=outline, width=width)

def arrow_down(x, y1, y2, color="#475569", w=4, s=14):
    draw.line([(x, y1), (x, y2 - s)], fill=color, width=w)
    draw.polygon([(x, y2), (x - s, y2 - s*1.4), (x + s, y2 - s*1.4)], fill=color)

def arrow_right(x1, y, x2, color="#475569", w=4, s=14):
    draw.line([(x1, y), (x2 - s, y)], fill=color, width=w)
    draw.polygon([(x2, y), (x2 - s*1.4, y - s), (x2 - s*1.4, y + s)], fill=color)

# Title Banner
draw.text((WIDTH//2, 48), "Morphological Memory v1.0.0: Empirical Scope, Evaluated Pipeline & Deferred Proposals",
          font=header_font, fill="#0f172a", anchor="mm")
draw.text((WIDTH//2, 92), "Explicit separation of evaluated software mechanisms (§§6.4, 6.6–6.9), retired biological substrates (§§6.1–6.3), and untested future proposals",
          font=italic_font, fill="#475569", anchor="mm")

# ZONE 1: EMPIRICALLY EVALUATED PIPELINE (Top Main Container)
rbox((60, 130, 2340, 880), fill="#f8fafc", outline="#1d4ed8", width=4, radius=24)
rbox((90, 150, 740, 198), fill="#1d4ed8", outline="#1d4ed8", width=1, radius=10)
draw.text((415, 174), "EMPIRICALLY EVALUATED IN v1.0.0 (SECTIONS 6.4, 6.6-6.9)", font=badge_font, fill="#ffffff", anchor="mm")

# Box A: Hybrid Lexical-Dense Retrieval (WP1 + WP2)
rbox((95, 225, 795, 535), fill="#eff6ff", outline="#2563eb", width=3)
draw.text((445, 262), "1. Hybrid Retrieval Layer (Arm B1)", font=title_font, fill="#1e3a8a", anchor="mm")
draw.text((445, 298), "SQLite FTS5 BM25 + 384-d Dense Equal RRF (WP1-WP2)", font=subtitle_font, fill="#2563eb", anchor="mm")
lines_a = [
    "• Zero-dependency FTS5 BM25 + all-MiniLM-L6-v2",
    "  dense embeddings fused via equal RRF (k = 60).",
    "• Query-centred 450-char snippet windows preserve",
    "  session headers & cut wasted pagination.",
    "• LongMemEval n=186 (gpt-4o): +9.14 pp over dense-only B0",
    "  (79.0% vs 69.9%, Holm p = 0.023) at -16.6% USD."
]
for i, ln in enumerate(lines_a):
    draw.text((120, 336 + i*31), ln, font=body_font, fill="#1e293b", anchor="lm")

# Arrow A -> B
arrow_right(795, 380, 855, color="#2563eb", w=4)

# Box B: Reactive Turn-0 Partial-Hint Priming (WP5)
rbox((855, 225, 1555, 535), fill="#eef2ff", outline="#4f46e5", width=3)
draw.text((1205, 262), "2. Turn-0 Partial-Hint Priming (WP5)", font=title_font, fill="#312e81", anchor="mm")
draw.text((1205, 298), "Reactive Query-Conditioned Pre-Fetch (NOT Bioelectric)", font=subtitle_font, fill="#4f46e5", anchor="mm")
lines_b = [
    "• Dual silence gate (sim >= 0.45 or sim >= 0.35 + kw)",
    "  injects partial hint into Turn-0 user message.",
    "• 100% KV-cache prefix invariant; v2.1 header warns",
    "  against premature satisfaction on updates.",
    "• Trade-off vs B1 (n=186): +1.08 pp acc (p=0.84, null),",
    "  -14.1% tools (Holm p=0.0002), +6.8% Gemini USD."
]
for i, ln in enumerate(lines_b):
    draw.text((880, 336 + i*31), ln, font=body_font, fill="#1e293b", anchor="lm")

# Arrow B -> C
arrow_right(1555, 380, 1615, color="#4f46e5", w=4)

# Box C: Decay-Weighted Graph & Convergent PPR Readout (v1.0.0)
rbox((1615, 225, 2305, 535), fill="#faf5ff", outline="#7c3aed", width=3)
draw.text((1960, 262), "3. Co-Activation Graph & Convergent PPR", font=title_font, fill="#4c1d95", anchor="mm")
draw.text((1960, 298), "Exponential Decay + Lyapunov-Stable Label Prop.", font=subtitle_font, fill="#7c3aed", anchor="mm")
lines_c = [
    "• Hebbian co-activation with exponential decay",
    "  (lambda=0.002/min; distinct from ACT-R power-law).",
    "• Repaired readout enforces strict contraction",
    "  (alpha = leak/(gamma+decay) = 0.55 < 1, rho=0.971).",
    "• Synthetic 2-hop: r@6=0.956 vs 0.500 1-hop cap.",
    "• Live Wipe-20 (n=20): Haiku -22.4% lat (Holm p=.005)."
]
for i, ln in enumerate(lines_c):
    draw.text((1640, 336 + i*31), ln, font=body_font, fill="#1e293b", anchor="lm")

# Bottom summary bar inside Zone 1: Operational Control & Ceiling Context
rbox((95, 575, 2305, 850), fill="#ffffff", outline="#94a3b8", width=2)
draw.text((1200, 610), "Convergent Steady-State Readout & Empirical Control Benchmarks (v1.0.0)", font=section_font, fill="#0f172a", anchor="mm")

# Left sub-card: Equation
rbox((125, 642, 1170, 825), fill="#f5f3ff", outline="#8b5cf6", width=2)
draw.text((647, 672), "Repaired Contractive Readout (Zhou et al. 2003 / Symmetric PPR)", font=subtitle_font, fill="#5b21b6", anchor="mm")
draw.text((647, 714), "V* = (I - alpha * G)^(-1) * b,    alpha = l / (gamma + delta) < 1", font=subtitle_font, fill="#1e1b4b", anchor="mm")
draw.text((647, 756), "Strictly contractive (rho(M) < 1); eliminates v0.7.0 Euler instability (rho = 1.015).", font=body_font, fill="#334155", anchor="mm")
draw.text((647, 790), "Multi-hop diffusion strictly reserved for multi-hop co-activation graphs.", font=body_font, fill="#334155", anchor="mm")

# Right sub-card: Fair Controls
rbox((1205, 642, 2275, 825), fill="#ecfdf5", outline="#059669", width=2)
draw.text((1740, 672), "Fair Controls & Ceilings Added in v1.0.0 Revision", font=subtitle_font, fill="#065f46", anchor="mm")
draw.text((1230, 712), "• LongMemEval Ceilings (Gemini, gpt-4o): Full-Context 86.7% ($0.167 cold /", font=body_font, fill="#1e293b", anchor="lm")
draw.text((1248, 742), "$0.0189 @95%-hit / $0.0111 @100%-hit), Oracle 90.0% ($0.010) vs B1/A 82.5% ($0.016-$0.018).", font=body_font, fill="#1e293b", anchor="lm")
draw.text((1230, 778), "• Wipe-20 Fair Access-Log Control (Arm B2): Chronological SQLite access log", font=body_font, fill="#1e293b", anchor="lm")
draw.text((1248, 808), "matches Arm A on Gemini (100% fc); Haiku A vs B1 -22.4% lat (-19.1% n=18; A vs B2 ns).", font=body_font, fill="#1e293b", anchor="lm")

# ZONE 2 (Bottom Left): RETIRED / FALSIFIED MECHANISMS
rbox((60, 920, 1140, 1430), fill="#fef2f2", outline="#dc2626", width=3, radius=20)
rbox((90, 942, 625, 988), fill="#dc2626", outline="#dc2626", width=1, radius=10)
draw.text((357, 965), "FALSIFIED & RETIRED IN v1.0.0 (SECTIONS 6.1-6.3)", font=badge_font, fill="#ffffff", anchor="mm")

ret_items = [
    ("1. Continuous FHN & Physarum Reservoirs (§§6.1–6.2)",
     "81-config validation/test grid: matched ESN beats tuned FHN & Physarum",
     "by 3.5x on MC (9.74 vs 2.74 / 0.02) and 37% on NARMA-10 (0.485 vs 0.772)."),
    ("2. Literal Physarum Competitive Flux Pruning (§6.3)",
     "Tero et al. (2010) flow rule over-prunes multi-constraint sets (recall@8",
     "= 0.22 vs 0.61 Hebbian decay); withdrawn from operational write rules."),
    ("3. Supercritical Unstable Setpoint Euler (v0.7.0, §6.4)",
     "Legacy leak=0.8 > gamma+decay=0.65 gave rho(M)=1.015 > 1, collapsing",
     "to recall=0.004 (1-hop) / 0.133 (2-hop) at K=200; replaced by convergent PPR.")
]
y0 = 1020
for head, l1, l2 in ret_items:
    draw.text((95, y0), head, font=subtitle_font, fill="#991b1b", anchor="lm")
    draw.text((110, y0 + 32), l1, font=body_font, fill="#334155", anchor="lm")
    draw.text((110, y0 + 62), l2, font=body_font, fill="#334155", anchor="lm")
    y0 += 130

# ZONE 3 (Bottom Right): DEFERRED / UNTESTED PROPOSALS (FUTURE SCOPE)
rbox((1190, 920, 2340, 1430), fill="#fffbeb", outline="#d97706", width=3, radius=20)
rbox((1220, 942, 1840, 988), fill="#d97706", outline="#d97706", width=1, radius=10)
draw.text((1530, 965), "DEFERRED / UNTESTED PROPOSALS (FUTURE SCOPE ONLY)", font=badge_font, fill="#ffffff", anchor="mm")

fut_items = [
    ("1. Filesystem as Extended Phenotype (Stigmergy)",
     "Clark & Chalmers external artifacts & Reid et al. avoidance trail analogy.",
     "Design concept only; no controlled filesystem-stigmergy ablation run."),
    ("2. Topological Gating & Dual-Rate Homeostasis",
     "Gap-junction wing compartmentalisation & protected lambda_core = 0 channel.",
     "Implemented in Open Amity scaffolding, not isolated in controlled ablations."),
    ("3. Native Inference Dynamics & External SOTA Baselines",
     "Soft prompts / attention gating / matched open-source Zep, Mem0 & HippoRAG 2",
     "comparisons remain open research directions on our 213 locked reserve items.")
]
y0 = 1020
for head, l1, l2 in fut_items:
    draw.text((1225, y0), head, font=subtitle_font, fill="#92400e", anchor="lm")
    draw.text((1240, y0 + 32), l1, font=body_font, fill="#334155", anchor="lm")
    draw.text((1240, y0 + 62), l2, font=body_font, fill="#334155", anchor="lm")
    y0 += 130

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figure1_architecture.png")
img.save(out, "PNG", dpi=(300, 300))
print("Saved:", out)
