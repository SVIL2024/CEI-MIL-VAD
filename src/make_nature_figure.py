"""Render the Nature-style CEI-MIL method framework figure.

All paths are environment-driven so the script is portable in an open-source
repository. Set NATURE_FIGURE_SCRIPTS to the directory containing
audit_panel_alignment.py and CEIMIL_FIGURE_OUT to the output directory.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get(
    "CEIMIL_ROOT", str(Path(__file__).resolve().parents[1])))
VADCLIP_ROOT = Path(os.environ.get(
    "VADCLIP_ROOT", str(PROJECT_ROOT / "third_party" / "VadCLIP-main")))
GBC_ROOT = Path(os.environ.get(
    "GBC_ROOT", str(PROJECT_ROOT / "third_party" / "GBC-VAD")))

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SCRIPTS = Path(os.environ.get(
    "NATURE_FIGURE_SCRIPTS",
    str(PROJECT_ROOT / "third_party" / "nature_figure_scripts")))
sys.path.insert(0, str(SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

OUT = Path(os.environ.get(
    "CEIMIL_FIGURE_OUT", str(PROJECT_ROOT / "paper")))
OUT.mkdir(parents=True, exist_ok=True)
width_mm = 183
height_mm = 78

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 6.4,
    "axes.linewidth": 0.0,
    "xtick.bottom": False,
    "ytick.left": False,
})

BLUE = "#1F5F99"
GREEN = "#257A55"
RED = "#A83432"
GRAY = "#4F555A"
LIGHT = "#F4F6F8"
EDGE = "#A8AFB5"


def box(ax, x, y, w, h, text, fc=LIGHT, ec=EDGE, tc=GRAY, fs=6.2, lw=0.9):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=ax.transAxes, linewidth=lw, edgecolor=ec, facecolor=fc)
    ax.add_patch(patch)
    ax.text(x, y, text, transform=ax.transAxes, ha="center", va="center",
            fontsize=fs, color=tc, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, color=GRAY, rad=0.0, lw=1.0, ms=7.0):
    patch = FancyArrowPatch(
        (x1, y1), (x2, y2), transform=ax.transAxes,
        arrowstyle="-|>", mutation_scale=ms, linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1)
    ax.add_patch(patch)


def cross(ax1, x1, y1, ax2, x2, y2, color=GRAY, rad=0.0, lw=1.0):
    start_fig = fig.transFigure.inverted().transform(ax1.transAxes.transform((x1, y1)))
    end_fig = fig.transFigure.inverted().transform(ax2.transAxes.transform((x2, y2)))
    patch = FancyArrowPatch(
        start_fig, end_fig, transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=7.0, linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1)
    fig.patches.append(patch)


def prepare_axis(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0.5, 0.96, title, transform=ax.transAxes, ha="center",
            va="top", fontsize=7.0, fontweight="bold", color=GRAY)


def main():
    global fig
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.55, 1.0],
                          left=0.015, right=0.985, top=0.88, bottom=0.08,
                          wspace=0.22)
    ax_a, ax_b, ax_c = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax, label, title in zip(
        (ax_a, ax_b, ax_c),
        ("a", "b", "c"),
        ("Training-only identification",
         "Learn a scene-invariant event branch",
         "Localize at full resolution"),
    ):
        prepare_axis(ax, title)
        ax.text(-0.03, 1.03, label, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=8.0, fontweight="bold", color=GRAY)

    # Panel a: fixed identification sources.
    box(ax_a, 0.52, 0.76, 0.84, 0.19,
        "Branch-screened VadCLIP teacher q", fc="#EAF1F8", ec=BLUE, tc=BLUE)
    box(ax_a, 0.52, 0.49, 0.84, 0.19,
        "Normal-video scene basis\nmean μ and subspace U", fc=LIGHT, ec=EDGE)
    box(ax_a, 0.52, 0.20, 0.84, 0.23,
        "Teacher high-score runs\nanchors μ̂, σ̂, αq", fc="#EAF1F8", ec=BLUE, tc=BLUE)
    arrow(ax_a, 0.12, 0.665, 0.12, 0.325, color=BLUE, rad=-0.35)
    ax_a.text(0.90, 0.66, "fixed", transform=ax_a.transAxes, ha="right",
              fontsize=5.6, color=BLUE, fontstyle="italic")

    # Panel b: learning mechanism (hero panel).
    box(ax_b, 0.14, 0.80, 0.24, 0.18,
        "Scene residual\nZ = X − cUᵀ", fc=LIGHT, ec=EDGE)
    box(ax_b, 0.46, 0.80, 0.36, 0.20,
        "Anchored event map\nμ ≈ μ̂, σ ≈ σ̂\nlearn α + bounded offsets",
        fc="#EAF1F8", ec=BLUE, tc=BLUE, fs=6.0)
    box(ax_b, 0.13, 0.43, 0.22, 0.15, "Scene swap\nc → c′",
        fc="#E8F3ED", ec=GREEN, tc=GREEN, fs=6.0)
    box(ax_b, 0.47, 0.43, 0.36, 0.19,
        "Invariance on\nμ, σ, α and smap", fc="#E8F3ED", ec=GREEN, tc=GREEN)
    box(ax_b, 0.46, 0.13, 0.52, 0.17,
        "ℓt = logit(qt) + Δθ + e(smapt − mean)", fc="#F9ECEB", ec=RED, tc=RED, fs=6.0)
    box(ax_b, 0.87, 0.43, 0.22, 0.22,
        "Top-k score\nframe / event\ninvariance",
        fc=LIGHT, ec=EDGE, fs=5.8)
    arrow(ax_b, 0.27, 0.80, 0.28, 0.80, color=GRAY)
    arrow(ax_b, 0.46, 0.68, 0.46, 0.53, color=GREEN)
    arrow(ax_b, 0.25, 0.43, 0.29, 0.43, color=GREEN)
    arrow(ax_b, 0.47, 0.335, 0.47, 0.22, color=RED)
    arrow(ax_b, 0.65, 0.43, 0.77, 0.43, color=GRAY)
    arrow(ax_b, 0.73, 0.21, 0.80, 0.32, color=GRAY, rad=-0.12)

    # Panel c: full-resolution localization.
    box(ax_c, 0.52, 0.76, 0.84, 0.19,
        "Full-resolution teacher\nrecomputed on untrimmed video",
        fc="#EAF1F8", ec=BLUE, tc=BLUE, fs=6.0)
    box(ax_c, 0.52, 0.47, 0.84, 0.19,
        "Interpolate correction\nand smooth over five snippets",
        fc=LIGHT, ec=EDGE, fs=6.0)
    box(ax_c, 0.52, 0.18, 0.84, 0.19,
        "Anomaly timeline\nwith event intervals", fc="#E8F3ED", ec=GREEN, tc=GREEN)
    arrow(ax_c, 0.52, 0.66, 0.52, 0.57, color=GRAY)
    arrow(ax_c, 0.52, 0.37, 0.52, 0.28, color=GRAY)

    # Cross-panel dependencies: short gutter connectors only, so no stroke
    # crosses panel titles or label interiors.
    cross(ax_a, 0.99, 0.72, ax_b, 0.01, 0.72, color=BLUE)
    cross(ax_b, 0.99, 0.32, ax_c, 0.10, 0.47, color=RED, rad=-0.05)

    fig.canvas.draw()
    report = require_matplotlib_panel_alignment(
        fig,
        json_out=OUT / "CEI_framework.alignment.json",
        overlay_svg=OUT / "CEI_framework.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
        panel_ids={ax_a: "a", ax_b: "b", ax_c: "c"},
        exemptions=[{
            "panels": ["b"],
            "checks": ["panel-width"],
            "reason": "hero learning panel is intentionally wider than setup and inference",
        }],
    )
    print("alignment:", report["verdict"])

    fig.savefig(OUT / "CEI_framework.svg", bbox_inches="tight")
    fig.savefig(OUT / "CEI_framework.pdf", bbox_inches="tight")
    fig.savefig(OUT / "CEI_framework.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / "CEI_framework.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "CEI_framework.pdf")


if __name__ == "__main__":
    main()
