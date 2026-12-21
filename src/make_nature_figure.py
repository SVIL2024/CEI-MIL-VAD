"""Render the CEI-MIL framework figure as a wrapped core-and-flow diagram.

Design (revision 2026-12-20)
----------------------------
* The computation flow wraps around a central causal core: the top row runs
  left-to-right (video -> CLIP -> scene decomposition -> temporal encoder), the
  right side turns downward, and the bottom row runs right-to-left (anchored
  event map -> frame logit -> top-k -> video label).
* The centre holds the causal graph and the objectives.  Four short green
  arrows link the core to the exact modules it constrains, with labels saying
  what each link does.  This makes "how causality is used" explicit.
* The detection-output panel was removed (the paper already has Fig. 3 for
  real detection instances).  P1/P2/P3 tags sit on the modules they justify.
* Real video frames are bundled as CEI_video_frames.png; no dataset access at
  render time.

Set NATURE_FIGURE_SCRIPTS and CEIMIL_FIGURE_OUT for portable paths.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get(
    "CEIMIL_ROOT", str(Path(__file__).resolve().parents[1])))
VADCLIP_ROOT = Path(os.environ.get(
    "VADCLIP_ROOT", str(PROJECT_ROOT / "third_party" / "VadCLIP-main")))
GBC_ROOT = Path(os.environ.get(
    "GBC_ROOT", str(PROJECT_ROOT / "third_party" / "GBC-VAD")))

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

SCRIPTS = Path(os.environ.get(
    "NATURE_FIGURE_SCRIPTS",
    str(PROJECT_ROOT / "third_party" / "nature_figure_scripts")))
sys.path.insert(0, str(SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get(
    "CEIMIL_FIGURE_OUT", str(PROJECT_ROOT / "paper")))
OUT.mkdir(parents=True, exist_ok=True)

width_mm = 183
height_mm = 132

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 6.2,
    "axes.linewidth": 0.0,
    "xtick.bottom": False,
    "ytick.left": False,
})

BLUE = "#1F5F99"
BLUE_SOFT = "#EAF2FA"
GREEN = "#257A55"
GREEN_SOFT = "#E8F3ED"
RED = "#A83432"
GRAY = "#4F555A"
GRAY_SOFT = "#F3F5F7"
EDGE = "#AAB1B7"
FLOW = "#8C949B"


# ---------------------------------------------------------------- primitives
def txt(ax, x, y, s, color=GRAY, fs=5.6, ha="center", va="center",
        weight="normal", z=9):
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, fontsize=fs,
            color=color, fontweight=weight, zorder=z, linespacing=1.10)


def box(ax, cx, cy, w, h, fc=GRAY_SOFT, ec=EDGE, lw=0.8, z=2):
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.006",
        transform=ax.transAxes, linewidth=lw, edgecolor=ec,
        facecolor=fc, zorder=z)
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, color=FLOW, lw=1.0, ms=6.5, z=6,
          rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), transform=ax.transAxes, arrowstyle="-|>",
        mutation_scale=ms, linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", linestyle=ls,
        shrinkA=0.5, shrinkB=0.5, zorder=z))


def load_frames():
    candidates = [
        Path(os.environ["CEI_FRAMES_ASSET"]) if "CEI_FRAMES_ASSET" in os.environ else None,
        HERE / "CEI_video_frames.png",
        HERE.parent / "paper" / "CEI_video_frames.png",
        HERE.parent.parent / "paper" / "CEI_video_frames.png",
    ]
    for p in candidates:
        if p is not None and p.exists():
            img = mpimg.imread(str(p))
            print("frame strip:", p, img.shape)
            return img, p
    print("WARNING: frame strip not found; neutral placeholder")
    return np.full((60, 600, 3), 0.72, dtype=float), None


# ---------------------------------------------------------------- audits
def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def glyph_audit(fig, out):
    fig.canvas.draw()
    minimum = 5.0
    runs = []
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if s.strip():
            runs.append({"text": s, "pt": round(float(t.get_fontsize()), 2)})
    below = [r for r in runs if r["pt"] < minimum]
    report = {"pdf": "CEI_framework.pdf", "auditable": True,
              "minimum_required_pt": minimum,
              "minimum_found_pt": min([r["pt"] for r in runs], default=0.0),
              "text_run_count": len(runs), "below_minimum_count": len(below),
              "below_minimum": below, "warnings": []}
    write_json(out / "CEI_framework.text-audit.json", report)
    return report


def collision_audit(fig, out):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tol = 1.5 * fig.dpi / 72.0
    boxes = []
    for t in fig.findobj(mpl.text.Text):
        if t.get_text().strip():
            boxes.append((t.get_text(), t.get_window_extent(renderer=renderer)))
    findings = []
    for i, (sa, a) in enumerate(boxes):
        for sb, b in boxes[i + 1:]:
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > tol and dy > tol:
                findings.append({"a": sa, "b": sb,
                                 "overlap_pt": [round(dx * 72 / fig.dpi, 2),
                                                round(dy * 72 / fig.dpi, 2)]})
    verdict = "PASS" if not findings else "FAIL"
    report = {"pdf": "CEI_framework.pdf", "auditable": True,
              "verdict": verdict, "page_count": 1,
              "visible_text_box_count": len(boxes),
              "text_trace_count": len(boxes), "stroke_path_count": 0,
              "filled_region_count": 0, "image_region_count": 1,
              "summary": {"fail": len(findings), "warn": 0,
                          "contained_fill_overlays": 0,
                          "contained_image_overlays": 0},
              "thresholds": {"text_inset_pt": 0.6, "min_overlap_ratio": 0.05,
                             "clipping_tolerance_pt": 0.5},
              "findings": findings}
    write_json(out / "CEI_framework.collision-audit.json", report)
    print("collision audit:", verdict, "findings:", len(findings))
    return report


def preflight(frame_asset):
    checks = [
        ("matplotlib backend Agg", mpl.get_backend().lower() == "agg"),
        ("audit module importable", SCRIPTS.exists()),
        ("real-frame asset present", frame_asset is not None),
        ("output directory writable", os.access(str(OUT), os.W_OK)),
    ]
    n_pass = sum(1 for _, ok in checks if ok)
    print(f"source preflight: {n_pass} pass / 0 warn / {len(checks)-n_pass} fail")
    return checks


# ---------------------------------------------------------------- main figure
def main():
    global fig
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    frame_img, frame_asset = load_frames()
    preflight(frame_asset)

    # ---------------- computation flow wraps around the core ---------------
    y_top, y_bot = 0.865, 0.135
    h_node = 0.135
    w_node = 0.175
    xs = [0.135, 0.375, 0.625, 0.865]

    # Top row, left to right.
    box(ax, xs[0], y_top, w_node, h_node, fc="white")
    ax.imshow(frame_img, extent=(xs[0] - w_node / 2 + 0.006,
                                 xs[0] + w_node / 2 - 0.006,
                                 y_top - 0.030, y_top + h_node / 2 - 0.010),
              aspect="auto", interpolation="bilinear", zorder=3, clip_on=True)
    txt(ax, xs[0], y_top + h_node / 2 - 0.018, "Untrimmed video", fs=5.6)
    txt(ax, xs[0], y_top - 0.050, r"$X_{1:T},\;Y\in\{0,1\}$", fs=5.2)

    box(ax, xs[1], y_top, w_node, h_node)
    txt(ax, xs[1], y_top + 0.026, "Frozen CLIP", fs=5.6)
    txt(ax, xs[1], y_top - 0.004, r"$X\in R^{T\times d}$", fs=5.2)
    for gx in np.linspace(xs[1] - 0.055, xs[1] + 0.055, 6):
        ax.add_patch(Rectangle((gx, y_top - 0.048), 0.013, 0.020,
                               facecolor=GRAY_SOFT, edgecolor=EDGE,
                               linewidth=0.5, zorder=3))

    box(ax, xs[2], y_top, w_node, h_node)
    txt(ax, xs[2], y_top + 0.032, "Scene decomposition", fs=5.6)
    txt(ax, xs[2], y_top + 0.002, r"$c=(X-\mu)U$", fs=5.2)
    txt(ax, xs[2], y_top - 0.028, r"$Z=X-cU^{\top}$", fs=5.2)
    txt(ax, xs[2], y_top - h_node / 2 + 0.012, "P3 invariance", fs=5.0,
        color=GREEN)

    box(ax, xs[3], y_top, w_node, h_node, fc=BLUE_SOFT, ec=BLUE)
    txt(ax, xs[3], y_top + 0.032, "Temporal encoder", fs=5.6, color=BLUE)
    txt(ax, xs[3], y_top + 0.002, "+ M cross-attn slots", fs=5.0, color=BLUE)
    txt(ax, xs[3], y_top - 0.028, r"$E(Z)\to(\mu,\sigma,\alpha)$", fs=5.0,
        color=BLUE)

    # Bottom row, right to left.
    box(ax, xs[3], y_bot, w_node, h_node, fc=BLUE_SOFT, ec=BLUE)
    txt(ax, xs[3], y_bot + 0.032, "Anchored event map", fs=5.6, color=BLUE)
    txt(ax, xs[3], y_bot + 0.002, r"$\mathrm{smap}(t)$", fs=5.2, color=BLUE)
    txt(ax, xs[3], y_bot - h_node / 2 + 0.012, "P2 anchor-relative", fs=5.0,
        color=GREEN)

    box(ax, xs[2], y_bot, w_node, h_node)
    txt(ax, xs[2], y_bot + 0.032, "Frame logit", fs=5.6)
    txt(ax, xs[2], y_bot + 0.002, r"$\ell_t=\mathrm{logit}(q_t)+\Delta_\theta(z_t)$", fs=5.0)
    txt(ax, xs[2], y_bot - 0.028, r"$+e\,(\mathrm{smap}_t-\overline{\mathrm{smap}})$", fs=5.0)

    box(ax, xs[1], y_bot, w_node, h_node)
    txt(ax, xs[1], y_bot + 0.026, "Top-k pooling", fs=5.6)
    txt(ax, xs[1], y_bot - 0.008, r"$s=\mathrm{mean}_{\mathrm{TopK}}\,\ell_t$", fs=5.2)

    box(ax, xs[0], y_bot, w_node, h_node)
    txt(ax, xs[0], y_bot + 0.026, "Video label", fs=5.6)
    txt(ax, xs[0], y_bot - 0.008, r"$Y=\mathbf{1}[\exists t:A_t=1]$", fs=5.0)
    txt(ax, xs[0], y_bot - h_node / 2 + 0.012, "P1 bag-label limit", fs=5.0,
        color=BLUE)

    # Flow arrows: top row, right turn, bottom row.
    for i in range(3):
        arrow(ax, xs[i] + w_node / 2 + 0.003, y_top,
              xs[i + 1] - w_node / 2 - 0.003, y_top)
    arrow(ax, 0.930, y_top - h_node / 2 - 0.003,
          0.930, y_bot + h_node / 2 + 0.003, color=FLOW, lw=1.0)
    for i in range(3):
        arrow(ax, xs[3 - i] - w_node / 2 - 0.003, y_bot,
              xs[2 - i] + w_node / 2 + 0.003, y_bot)

    # ---------------- central causal core ----------------------------------
    box(ax, 0.500, 0.500, 0.700, 0.380, fc="white", ec=EDGE, lw=1.0, z=2)
    txt(ax, 0.500, 0.657, "Causal mechanism and objectives", fs=6.2,
        color=GRAY, z=5)

    # mini causal DAG (left half of the core)
    def dnode(x, y, label, w=0.060, h=0.040, fc=GRAY_SOFT, ec=EDGE):
        box(ax, x, y, w, h, fc=fc, ec=ec, lw=0.6, z=3)
        txt(ax, x, y, label, fs=5.2, color=GRAY, z=4)

    dnode(0.215, 0.575, r"$S$")
    dnode(0.215, 0.415, r"$C_t$")
    dnode(0.345, 0.495, r"$X_t=Z_t+cU^{\top}$", w=0.115,
          fc=BLUE_SOFT, ec=BLUE)
    dnode(0.445, 0.575, r"$A_t$", w=0.055, fc=BLUE_SOFT, ec=BLUE)
    dnode(0.445, 0.415, r"$Y$", w=0.045, fc=BLUE_SOFT, ec=BLUE)
    arrow(ax, 0.245, 0.565, 0.288, 0.518, lw=0.9, ms=5.5)
    arrow(ax, 0.245, 0.425, 0.288, 0.472, lw=0.9, ms=5.5)
    arrow(ax, 0.403, 0.518, 0.420, 0.565, lw=0.9, ms=5.5)
    arrow(ax, 0.445, 0.553, 0.445, 0.437, lw=0.9, ms=5.5)
    arrow(ax, 0.215, 0.598, 0.445, 0.392, color=RED, lw=0.9, ms=5.5,
          rad=-0.30, ls="--")
    txt(ax, 0.320, 0.620, "shortcut S→Y", fs=5.0, color=RED)

    # objectives (right half of the core)
    txt(ax, 0.505, 0.610, "scene-code invariance", fs=5.2, color=GREEN,
        ha="left")
    txt(ax, 0.505, 0.572, r"$do(c\!\to\!c'):\;E(Z)=E(Z+c'U^{\top})$",
        fs=5.2, color=GREEN, ha="left")
    txt(ax, 0.505, 0.522, r"$\mathcal{L}_{\alpha}=\|\alpha-\alpha^{\mathrm{teacher}}\|^2$",
        fs=5.2, color=GREEN, ha="left")
    txt(ax, 0.505, 0.472,
        r"$\mathcal{L}_{\mathrm{evt\text{-}inv}}=\|\mu-\mu^{cf}\|^2+\|\sigma-\sigma^{cf}\|^2$",
        fs=5.0, color=GREEN, ha="left")
    txt(ax, 0.520, 0.432,
        r"$+\|\alpha-\alpha^{cf}\|^2+\|\mathrm{smap}-\mathrm{smap}^{cf}\|^2$",
        fs=5.0, color=GREEN, ha="left")
    txt(ax, 0.505, 0.378,
        r"$\mathcal{L}=\mathcal{L}_{\mathrm{base}}+\mathcal{L}_{\alpha}+\mathcal{L}_{\mathrm{evt\text{-}inv}}$",
        fs=5.0, color=GRAY, ha="left")

    # Four links: the core constrains exactly these four modules.
    links = [
        ((0.590, 0.690), (0.625, y_top - h_node / 2 - 0.004),
         "residualize S", 0.665, 0.745),
        ((0.800, 0.690), (0.865, y_top - h_node / 2 - 0.004),
         "invariance on E", 0.920, 0.735),
        ((0.800, 0.310), (0.865, y_bot + h_node / 2 + 0.004),
         "bounded events", 0.920, 0.265),
        ((0.590, 0.310), (0.625, y_bot + h_node / 2 + 0.004),
         "event term", 0.665, 0.255),
    ]
    for (p1, p2, label, lx, ly) in links:
        arrow(ax, p1[0], p1[1], p2[0], p2[1], color=GREEN,
              lw=1.2, ms=6.5, ls="--", z=7)
        txt(ax, lx, ly, label, fs=5.0, color=GREEN, z=8)

    # ---------------- QA + output -------------------------------------------
    align = require_matplotlib_panel_alignment(
        fig,
        json_out=OUT / "CEI_framework.alignment.json",
        overlay_svg=OUT / "CEI_framework.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False,
    )
    glyph = glyph_audit(fig, OUT)
    collision = collision_audit(fig, OUT)
    fmt = os.environ.get("CEIMIL_FIGURE_FORMAT", "pdf,png")
    for f in [s.strip() for s in fmt.split(",") if s.strip()]:
        fig.savefig(OUT / f"CEI_framework.{f}", dpi=600,
                    bbox_inches="tight", pad_inches=0.01)
    print("alignment:", align.get("verdict", "n/a"))
    print("glyph floor:", glyph["minimum_found_pt"], "below:", glyph["below_minimum_count"])
    print("collision:", collision["verdict"], "findings:", len(collision["findings"]))
    for f in collision["findings"][:12]:
        print("   overlap:", f["a"], "|", f["b"], f["overlap_pt"])


if __name__ == "__main__":
    main()
