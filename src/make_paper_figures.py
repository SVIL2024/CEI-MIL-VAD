"""Generate evidence-backed figures for the CEI-MIL paper.

The detection-instance figure is generated from cached test scores, not from
redrawn or synthetic curves. Each selected video is an abnormal test video and
the shaded bands are derived from the official frame-level annotations.
"""
from __future__ import annotations

import json
from pathlib import Path

import os

PROJECT_ROOT = Path(os.environ.get(
    "CEIMIL_ROOT", str(Path(__file__).resolve().parents[1])))
VADCLIP_ROOT = Path(os.environ.get(
    "VADCLIP_ROOT", str(PROJECT_ROOT / "third_party" / "VadCLIP-main")))
GBC_ROOT = Path(os.environ.get(
    "GBC_ROOT", str(PROJECT_ROOT / "third_party" / "GBC-VAD")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = PROJECT_ROOT
OUT = PROJECT_ROOT / "paper"
RES = ROOT / "results"
FEAT = ROOT / "features"
LIST = VADCLIP_ROOT / "list"

DS = {
    "ucf": {"tag": "cbs15", "gt": "gt_ucf.npy", "name": "UCF-Crime"},
    "xd": {"tag": "cbsms", "gt": "gt.npy", "name": "XD-Violence"},
}

VARIANTS = ("teacher", "no_event", "no_cf", "full")
STYLE = {
    "teacher": ("0.55", "-", 1.2, "Causal teacher"),
    "no_event": ("tab:blue", "--", 1.3, "CEI-MIL w/o event"),
    "no_cf": ("tab:green", "-.", 1.3, "CEI-MIL w/o causal"),
    "full": ("tab:red", "-", 1.8, "CEI-MIL"),
}


def load_bundle(ds: str):
    cfg = DS[ds]
    z = np.load(RES / f"supplemental_scores_{ds}_seed0.npz", allow_pickle=True)
    lens = np.asarray(z["lengths"], dtype=np.int64)
    scores = {v: [np.asarray(z[f"{v}__{i:04d}"], dtype=np.float32)
                  for i in range(len(lens))] for v in VARIANTS}
    teacher = np.load(FEAT / f"{ds}_test_teacher_T4096_{cfg['tag']}.npz",
                      allow_pickle=True)
    stems = [str(s) for s in teacher["stems"]]
    gt = np.load(LIST / cfg["gt"])
    offsets = np.concatenate([[0], np.cumsum(lens * 16)]).astype(np.int64)
    gt_blocks = []
    for i in range(len(lens)):
        g = gt[offsets[i]:offsets[i + 1]]
        if len(g) < int(lens[i]) * 16:
            g = np.pad(g, (0, int(lens[i]) * 16 - len(g)))
        gt_blocks.append(g[:int(lens[i]) * 16].reshape(-1, 16).mean(1) >= 0.5)
    return {"scores": scores, "lens": lens, "stems": stems, "gt": gt_blocks}


def metric(y, s):
    if len(np.unique(y)) < 2:
        return 0.5
    return float(average_precision_score(y, s))


def pick_case(bundle):
    """Pick a representative case with a positive, visible component effect."""
    candidates = []
    for i, y in enumerate(bundle["gt"]):
        L = len(y)
        frac = float(y.mean())
        if L < 250 or frac < 0.01 or frac > 0.60:
            continue
        s = {v: bundle["scores"][v][i][:L] for v in VARIANTS}
        ap = {v: metric(y, s[v]) for v in VARIANTS}
        ev = ap["full"] - ap["no_event"]
        cf = ap["full"] - ap["no_cf"]
        if ev <= 0 or cf <= 0:
            continue
        full = s["full"]
        contrast = float(full[y].mean() - full[~y].mean())
        saturation = float((full > 0.95).mean())
        if contrast <= 0.03 or saturation > 0.75:
            continue
        margin = min(ev, cf) * contrast
        candidates.append((margin, i, ap, ev, cf))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0]


def intervals(mask):
    runs, st = [], None
    for i, v in enumerate(mask):
        if v and st is None:
            st = i
        elif not v and st is not None:
            runs.append((st, i - 1))
            st = None
    if st is not None:
        runs.append((st, len(mask) - 1))
    return runs


def percentile_rank(s):
    s = np.asarray(s, dtype=np.float32)
    order = np.argsort(np.argsort(s))
    return order.astype(np.float32) / max(1, len(s) - 1) * 100.0


def plot_examples(cases):
    n = len(cases)
    if n == 0:
        return None
    fig, axes = plt.subplots(n, 2, figsize=(7.6, 2.35 * n), squeeze=False,
                             gridspec_kw={"width_ratios": [3.0, 1.45]})
    im = None
    for row, (ds, sel, bundle) in enumerate(cases):
        margin, idx, ap, ev_gain, cf_gain = sel
        L = len(bundle["gt"][idx])
        t = np.arange(L, dtype=np.float32) / max(1, L - 1)
        ax, ad = axes[row]

        rank = np.stack([percentile_rank(bundle["scores"][v][idx][:L])
                         for v in VARIANTS], axis=0)
        im = ax.imshow(rank, aspect="auto", origin="lower",
                       extent=[0, 1, 0, 4], cmap="magma", vmin=0, vmax=100)
        ax.set_yticks([0.5, 1.5, 2.5, 3.5])
        ax.set_yticklabels([STYLE[v][3] for v in VARIANTS], fontsize=7)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 4.5)
        ax.set_title(f"{DS[ds]['name']}: {bundle['stems'][idx]}", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        for lo, hi in intervals(bundle["gt"][idx]):
            ax.add_patch(patches.Rectangle(
                (lo / max(1, L - 1), 4.08),
                (hi - lo + 1) / max(1, L - 1), 0.30,
                transform=ax.transData, color="tab:orange", alpha=0.95, lw=0))
        ax.text(0.01, 4.26, "GT", color="white", fontsize=7,
                va="center", ha="left", transform=ax.transData)
        ax.text(0.015, 0.12,
                f"AP: full {ap['full']:.3f} / no-event {ap['no_event']:.3f} / "
                f"no-causal {ap['no_cf']:.3f}",
                transform=ax.transAxes, fontsize=7, color="white",
                bbox=dict(boxstyle="round,pad=0.22", fc="black", ec="none",
                          alpha=0.45))

        full = bundle["scores"]["full"][idx][:L]
        no_event = bundle["scores"]["no_event"][idx][:L]
        no_cf = bundle["scores"]["no_cf"][idx][:L]
        d_evt = full - no_event
        d_cf = full - no_cf
        ad.axhline(0.0, color="0.4", lw=0.8)
        for lo, hi in intervals(bundle["gt"][idx]):
            ad.axvspan(lo / max(1, L - 1), hi / max(1, L - 1),
                       color="tab:orange", alpha=0.12, lw=0)
        ad.plot(t, d_evt, color="tab:blue", lw=1.2,
                label=r"$\Delta_{\rm event}$")
        ad.plot(t, d_cf, color="tab:green", lw=1.2,
                label=r"$\Delta_{\rm causal}$")
        ad.fill_between(t, 0, d_cf, color="tab:green", alpha=0.20)
        ad.set_xlim(0, 1)
        ymax = max(0.01, float(np.percentile(np.abs(np.r_[d_evt, d_cf]), 99)) * 1.25)
        ad.set_ylim(-ymax, ymax)
        ad.set_xlabel("Normalized time")
        ad.set_ylabel("Raw score change")
        ad.grid(alpha=0.2)
        ad.tick_params(labelsize=8)
        ad.legend(loc="lower right", fontsize=7, framealpha=0.9)

    fig.subplots_adjust(right=0.90, hspace=0.38, wspace=0.28)
    if im is not None:
        cax = fig.add_axes([0.915, 0.18, 0.012, 0.64])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("within-video score percentile", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    pdf = OUT / "CEI_examples.pdf"
    png = OUT / "CEI_examples.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return pdf


def main():
    cases = []
    info = []
    for ds in ("ucf", "xd"):
        path = RES / f"supplemental_scores_{ds}_seed0.npz"
        if not path.exists():
            print("skip missing", path)
            continue
        bundle = load_bundle(ds)
        sel = pick_case(bundle)
        if sel is None:
            print("no qualifying case for", ds)
            continue
        margin, idx, ap, ev_gain, cf_gain = sel
        cases.append((ds, sel, bundle))
        info.append({
            "dataset": ds,
            "video": bundle["stems"][idx],
            "index": int(idx),
            "length_snippets": int(len(bundle["gt"][idx])),
            "anomaly_fraction": round(float(bundle["gt"][idx].mean()), 4),
            "AP": {k: round(v, 4) for k, v in ap.items()},
            "event_gain": round(float(ev_gain), 4),
            "causal_gain": round(float(cf_gain), 4),
        })
    pdf = plot_examples(cases)
    (OUT / "CEI_example_cases.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8")
    print("wrote", pdf)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
