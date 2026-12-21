"""Anchor-coverage probe for CEI-MIL (cached seed-0 scores, no retraining).

Question: does teacher-anchored event timing beat random anchors precisely
on the videos where the teacher's pseudo-event anchors overlap the annotated
ground-truth event?

Method
  1. Load cached per-video snippet-level scores (teacher / full / no_event /
     random_anchor) from results/supplemental_scores_{ds}_seed0.npz.
  2. Re-extract pseudo-event anchors from the cached teacher scores with the
     exact pseudo_events rule (smooth=5, high_q=0.75, min_frac=0.015, top-4
     by peak) -- rule copied verbatim from cei_mil.pseudo_events.
  3. An abnormal video is "covered" if any anchor interval overlaps any GT
     interval (REBA gt_segment/gt_label; frame coords / 16 -> snippet coords).
  4. Within covered / missed / all subsets report, per variant:
     - prevalence-matched event F1 @ IoU 0.5 (the paper's tab:event metric,
       via the standalone interval_metrics.event_metrics);
     - binary-segmentation mAP@IoU under the official_rel and top20 threshold
       policies (REBA proposal/NMS/matching rules via map_iou_probe).

Read-only analysis: loads cached scores, writes one JSON. No training, no GPU.

Usage:
    python anchor_coverage_probe.py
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

import numpy as np

import map_iou_probe as miou
import interval_metrics as im

ROOT = PROJECT_ROOT
OUT = ROOT / "results"
VARIANTS = ("teacher", "full", "no_event", "random_anchor")
POLICIES = ("official_rel", "top20")
FRAME_PER_SNIPPET = 16


# --- anchor extraction: rule copied verbatim from cei_mil.pseudo_events -----
def extract_anchor_runs(score, smooth=5, high_q=0.75, min_frac=0.015,
                        n_events=4):
    """Return top-n_events (start, end) snippet-index runs above high_q."""
    q = np.asarray(score, dtype=np.float32)
    L = len(q)
    if L < 4:
        return []
    if smooth and int(smooth) > 1:
        k = np.ones(int(smooth), dtype=np.float32) / int(smooth)
        q = np.convolve(q, k, mode="same")
    thr = float(np.quantile(q, high_q))
    high = q >= thr
    runs, st = [], None
    for j, h in enumerate(high):
        if h and st is None:
            st = j
        elif not h and st is not None:
            runs.append((st, j - 1))
            st = None
    if st is not None:
        runs.append((st, L - 1))
    min_len = max(2, int(L * min_frac))
    runs = [(a, b) for a, b in runs if b - a + 1 >= min_len]
    runs = sorted(runs, key=lambda r: float(q[r[0]:r[1] + 1].max()),
                  reverse=True)[:n_events]
    return runs


def anchor_intervals(runs, L):
    """pseudo_events mu/sig -> snippet intervals [mu*L - sig*L, mu*L + sig*L]."""
    out = []
    for a, b in runs:
        mu = (a + b) / (2.0 * max(1, L - 1))
        sig = max(0.02, (b - a + 1) / (2.0 * L))
        out.append((mu * L - sig * L, mu * L + sig * L))
    return out


def overlaps(iv_a, iv_b):
    """Any positive overlap between two continuous intervals."""
    return min(iv_a[1], iv_b[1]) - max(iv_a[0], iv_b[0]) > 0.0


def interval_iou(iv_a, iv_b):
    inter = max(0.0, min(iv_a[1], iv_b[1]) - max(iv_a[0], iv_b[0]))
    union = (iv_a[1] - iv_a[0]) + (iv_b[1] - iv_b[0]) - inter
    return inter / union if union > 1e-12 else 0.0


# --- GT ---------------------------------------------------------------------
def gt_frame_intervals(ds):
    """Per-video GT anomaly intervals in FRAME coords ('A' labels excluded)."""
    return miou.load_gt_segments(ds)


def to_snippet(iv_frame):
    return (iv_frame[0] / FRAME_PER_SNIPPET, iv_frame[1] / FRAME_PER_SNIPPET)


def gt_snippet_mask(ivs_snippet, L):
    """Binary snippet-level GT mask from continuous snippet intervals."""
    m = np.zeros(L, dtype=bool)
    for a, b in ivs_snippet:
        lo = max(0, int(np.floor(a)))
        hi = min(L, int(np.floor(b)) + 1)
        if hi > lo:
            m[lo:hi] = True
    return m


# --- per-subset metrics ------------------------------------------------------
def subset_metrics(ds, scores, idx, gt_frames, gt_snip):
    """Event F1 (prevalence, IoU .5) + binary mAP@IoU for each variant."""
    out = {}
    if not idx:
        return {v: {"n_videos": 0} for v in VARIANTS}
    gt_masks = [np.repeat(gt_snippet_mask(gt_snip[i],
                                          len(scores["full"][i])),
                          FRAME_PER_SNIPPET) for i in idx]
    gts_frames = [gt_frames[i] for i in idx]
    for v in VARIANTS:
        ss = [scores[v][i] for i in idx]
        entry = {"n_videos": len(idx)}
        ev = im.event_metrics(ds, ss, gt_masks, "prevalence", 0.5)
        entry["event_f1"] = ev["event_f1"]
        entry["event_precision"] = ev["event_precision"]
        entry["event_recall"] = ev["event_recall"]
        entry["fragmentation"] = ev["fragmentation_ratio"]
        for pol in POLICIES:
            props = [miou.proposals(
                np.repeat(np.asarray(s, dtype=np.float32),
                          FRAME_PER_SNIPPET), pol) for s in ss]
            per_iou = [miou.pooled_ap_iou(gts_frames, props, thr)
                       for thr in miou.IOU_LIST]
            entry[f"map_iou_{pol}"] = round(
                100 * float(np.mean(per_iou)), 3)
        out[v] = entry
    return out


def analyze_ds(ds, z):
    n = int(len(z["lengths"]))
    scores = {v: [np.asarray(z[f"{v}__{i:04d}"], dtype=np.float32)
                  for i in range(n)] for v in VARIANTS}
    gt_frames = gt_frame_intervals(ds)
    assert len(gt_frames) == n, f"{ds}: GT videos {len(gt_frames)} != {n}"
    gt_snip = [[to_snippet(iv) for iv in ss] for ss in gt_frames]
    abnormal = [i for i in range(n) if gt_snip[i]]

    covered, missed = [], []
    strict_covered = 0
    anchor_counts = []
    for i in abnormal:
        L = len(scores["teacher"][i])
        ivs = anchor_intervals(extract_anchor_runs(scores["teacher"][i]), L)
        anchor_counts.append(len(ivs))
        hit = any(overlaps(iv, g) for iv in ivs for g in gt_snip[i])
        hit_strict = any(interval_iou(iv, g) >= 0.5
                         for iv in ivs for g in gt_snip[i])
        strict_covered += int(hit_strict)
        (covered if hit else missed).append(i)

    subsets = {
        "covered": subset_metrics(ds, scores, covered, gt_frames, gt_snip),
        "missed": subset_metrics(ds, scores, missed, gt_frames, gt_snip),
        "all": subset_metrics(ds, scores, abnormal, gt_frames, gt_snip),
    }
    return {
        "n_test_videos": n,
        "n_abnormal": len(abnormal),
        "n_covered_any_overlap": len(covered),
        "n_covered_iou50": strict_covered,
        "n_missed": len(missed),
        "coverage_any_overlap": round(len(covered) / max(1, len(abnormal)), 4),
        "mean_anchors_per_abnormal_video": round(
            float(np.mean(anchor_counts)) if anchor_counts else 0.0, 3),
        "subsets": subsets,
    }


def main():
    report = {
        "protocol": (
            "Anchor-coverage probe on cached seed-0 full-resolution scores "
            "(supplemental_scores_*_seed0.npz, no retraining). Anchors are "
            "re-extracted from the cached teacher scores with the exact "
            "cei_mil.pseudo_events rule (smooth=5, q=0.75, min_frac=0.015, "
            "top-4 peak); note the cached teacher is already full_smooth=5, "
            "so total smoothing differs slightly from the training-time "
            "T=4096 pipeline. A video is 'covered' when any anchor interval "
            "overlaps any REBA GT anomaly interval (any-overlap rule; strict "
            "IoU>=0.5 count also reported). Event F1 is the paper's "
            "prevalence-matched metric at IoU 0.5; mAP@IoU follows the REBA "
            "binary-segmentation protocol of map_iou_probe.py. Paired "
            "full-minus-random gaps within a subset are the comparison of "
            "interest; absolute values are not comparable across subsets "
            "with different GT difficulty."),
        "iou_thresholds": miou.IOU_LIST,
        "policies": list(POLICIES),
        "results": {},
    }
    for ds in ("ucf", "xd"):
        z = np.load(OUT / f"supplemental_scores_{ds}_seed0.npz")
        res = analyze_ds(ds, z)
        report["results"][ds] = res
        print(f"\n=== {ds}: abnormal={res['n_abnormal']} "
              f"covered={res['n_covered_any_overlap']} "
              f"({res['coverage_any_overlap']:.3f}) "
              f"missed={res['n_missed']} "
              f"anchors/video={res['mean_anchors_per_abnormal_video']} ===")
        header = (f"{'subset':10s} {'variant':14s} "
                  f"{'F1':>7s} {'mAP_rel':>8s} {'mAP_top20':>10s}")
        print(header)
        for name, sub in res["subsets"].items():
            for v in VARIANTS:
                e = sub[v]
                print(f"{name:10s} {v:14s} {e.get('event_f1', 0):7.4f} "
                      f"{e.get('map_iou_official_rel', 0):8.3f} "
                      f"{e.get('map_iou_top20', 0):10.3f}")
        for name in ("covered", "missed"):
            full = res["subsets"][name]["full"]
            rand = res["subsets"][name]["random_anchor"]
            base = res["subsets"][name]["no_event"]
            print(f"[GAP {name:7s}] full-random: "
                  f"F1 {full['event_f1'] - rand['event_f1']:+.4f} "
                  f"mAP_rel {full['map_iou_official_rel'] - rand['map_iou_official_rel']:+.3f} "
                  f"mAP_top20 {full['map_iou_top20'] - rand['map_iou_top20']:+.3f} | "
                  f"full-no_event: "
                  f"F1 {full['event_f1'] - base['event_f1']:+.4f} "
                  f"mAP_rel {full['map_iou_official_rel'] - base['map_iou_official_rel']:+.3f} "
                  f"mAP_top20 {full['map_iou_top20'] - base['map_iou_top20']:+.3f}")
    path = OUT / "anchor_coverage_probe.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nWrote", path)


if __name__ == "__main__":
    main()
