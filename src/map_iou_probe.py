"""Class-agnostic (binary-segmentation) mAP@IoU probe for CEI-MIL.

The official REBA/VadCLIP mAP@IoU protocol consumes class-conditional
softmax logits (14 classes on UCF, 7 on XD) and averages AP over classes.
Our method emits one binary anomaly score per temporal segment, so the
published numbers are not directly comparable.  This probe keeps the
official proposal / NMS / IoU-matching rules, but pools all anomaly
intervals of a video into one class (normal-video intervals labelled 'A'
are excluded from GT).

Because the official relative threshold (max - 0.6*(max-min)) saturates on
a binary score, we evaluate a small pre-specified set of threshold policies
and report all of them.  The comparison of interest is always the *paired*
gap full - teacher under the same policy.

Scores are cached seed-0 full-resolution scores from
supplemental_experiments.py (no retraining).

Usage:
    python map_iou_probe.py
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

ROOT = PROJECT_ROOT
OUT = ROOT / "results"
LIST = Path(os.environ.get(
    "REBA_LIST_ROOT",
    str(PROJECT_ROOT / "third_party" / "REBA-official" / "list")))
VARIANTS = ("teacher", "full", "no_event", "no_cf", "random_anchor")
IOU_LIST = [0.1, 0.2, 0.3, 0.4, 0.5]
POLICIES = ("official_rel", "top01", "top05", "top10", "top20",
            "abs090", "abs095", "abs099")


def nms(dets, thresh=0.6):
    """Same rule as REBA utils/*_detectionMAP.nms; dets are [start, end]."""
    if len(dets) == 0:
        return []
    dets = np.asarray(dets, dtype=np.float64)
    order = np.arange(len(dets))
    x1, x2 = dets[:, 0], dets[:, 1]
    lengths = x2 - x1
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1)
        ovr = inter / np.maximum(1e-12, lengths[i] + lengths[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


def threshold_for(f, policy):
    f = np.asarray(f, dtype=np.float64)
    if policy == "official_rel":
        return float(f.max()) - 0.6 * (float(f.max()) - float(f.min()))
    if policy.startswith("top"):
        q = int(policy[3:]) / 100.0
        return float(np.quantile(f, 1.0 - q))
    if policy.startswith("abs"):
        return float(policy[3:]) / 100.0
    raise ValueError(policy)


def proposals(score, policy, nms_thr=0.6):
    """Relative/quantile/absolute threshold segmentation + official NMS."""
    f = np.asarray(score, dtype=np.float64)
    if f.size < 4:
        return []
    thr = threshold_for(f, policy)
    binpred = np.concatenate([[0.0], (f > thr).astype(np.float64), [0.0]])
    diff = np.diff(binpred)
    starts = [k for k, v in enumerate(diff) if v == 1]
    ends = [k for k, v in enumerate(diff) if v == -1]
    # Official segment score = peak score + 0.7 * video-level class score.
    # For the binary case the video score is the mean of the top 1/16 frames.
    c_video = float(np.mean(np.sort(f)[::-1][:max(1, f.size // 16)]))
    cand = []
    for s, e in zip(starts, ends):
        if e - s >= 2:
            cand.append([s, e, float(f[s:e].max()) + 0.7 * c_video])
    if not cand:
        return []
    cand = np.asarray(cand)
    cand = cand[np.argsort(-cand[:, 2])]
    keep = nms(cand[:, :2], nms_thr)
    return [tuple(map(float, cand[k])) for k in keep]


def load_gt_segments(ds):
    seg = np.load(LIST / f"gt_segment_{ds}.npy", allow_pickle=True)
    lab = np.load(LIST / f"gt_label_{ds}.npy", allow_pickle=True)
    return [[(int(a), int(b)) for (a, b), name in zip(ss, ll)
             if name != "A" and int(b) > int(a)]
            for ss, ll in zip(seg, lab)]


def pooled_ap_iou(gts, score_lists, thr):
    """Global (pooled) AP for the binary anomaly class, official matching."""
    remaining = [list(g) for g in gts]
    tp = []
    for g, scores in zip(remaining, score_lists):
        for s, e, _ in scores:
            best_j, best_iou = None, thr
            for j, (a, b) in enumerate(g):
                inter = max(0, min(e, b) - max(s, a))
                union = max(1e-12, (e - s) + (b - a) - inter)
                v = inter / union
                if v >= best_iou:
                    best_iou, best_j = v, j
            if best_j is not None:
                g.pop(best_j)
                tp.append(1)
            else:
                tp.append(0)
    gtpos = sum(len(g) for g in gts)
    if gtpos == 0 or sum(tp) == 0:
        return 0.0
    tp_c = np.cumsum(tp)
    rank = np.arange(1, len(tp) + 1)
    return float(np.sum(tp_c / rank * tp) / gtpos)


def evaluate(ds, scores):
    gts = load_gt_segments(ds)
    assert len(gts) == len(scores["full"])
    out = {}
    for pol in POLICIES:
        props = {}
        n_prop = {}
        for name in VARIANTS:
            props[name] = [proposals(np.repeat(np.asarray(s, np.float32), 16), pol)
                           for s in scores[name]]
            n_prop[name] = sum(len(p) for p in props[name])
        per_iou = {}
        for thr in IOU_LIST:
            per_iou[thr] = {name: pooled_ap_iou(gts, props[name], thr)
                            for name in VARIANTS}
        out[pol] = {
            "per_iou": {name: [round(100 * per_iou[t][name], 3) for t in IOU_LIST]
                        for name in VARIANTS},
            "map": {name: round(100 * float(np.mean([per_iou[t][name]
                                                     for t in IOU_LIST])), 3)
                    for name in VARIANTS},
            "proposals": n_prop,
        }
    return {"gt_anomaly_intervals": sum(len(g) for g in gts), "policies": out}


def main():
    report = {
        "protocol": (
            "Binary-segmentation mAP@IoU: proposal/NMS/matching rules copied "
            "from REBA utils/*_detectionMAP.py, but a single anomaly class is "
            "used (normal-video intervals labelled 'A' excluded from GT). "
            "Absolute values are NOT comparable to published "
            "class-conditional numbers; only paired full-minus-teacher gaps "
            "under the same threshold policy are meaningful."),
        "iou_thresholds": IOU_LIST, "policies": list(POLICIES),
        "results": {},
    }
    for ds in ("ucf", "xd"):
        z = np.load(OUT / f"supplemental_scores_{ds}_seed0.npz")
        n = len(z["lengths"])
        scores = {v: [np.asarray(z[f"{v}__{i:04d}"], dtype=np.float32)
                      for i in range(n)] for v in VARIANTS}
        res = evaluate(ds, scores)
        report["results"][ds] = res
        print(f"\n=== {ds} binary-segmentation mAP@IoU (%) | "
              f"GT anomaly intervals={res['gt_anomaly_intervals']} ===")
        print(f"{'policy':12s} " + " ".join(f"{v:>12s}" for v in VARIANTS)
              + "   full-teacher")
        for pol in POLICIES:
            m = res["policies"][pol]["map"]
            gap = m["full"] - m["teacher"]
            print(f"{pol:12s} " + " ".join(f"{m[v]:12.3f}" for v in VARIANTS)
                  + f"   {gap:+8.3f} ({gap/max(m['teacher'],1e-9)*100:+.1f}%)")
    path = OUT / "map_iou_probe.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nWrote", path)


if __name__ == "__main__":
    main()
