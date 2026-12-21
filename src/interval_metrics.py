"""Standalone interval/event metrics for the read-only CEI-MIL probes.

This module contains self-contained copies of ``intervals``, ``iou``,
``match_events`` and ``event_metrics`` from ``supplemental_experiments.py``.
It exists so ``anchor_coverage_probe.py`` and ``anchor_coverage_bootstrap.py``
can be run from the released repository without importing the VadCLIP / GBC
training stack or requiring third-party checkpoints.

The implementations are copied verbatim; metric values are unchanged.
"""
from __future__ import annotations

import numpy as np


def intervals(mask, min_len=16, max_gap=16):
    """Run-length encode a boolean mask, then merge short gaps."""
    mask = np.asarray(mask, dtype=bool)
    runs = []
    st = None
    for i, h in enumerate(mask):
        if h and st is None:
            st = i
        elif not h and st is not None:
            runs.append([st, i - 1])
            st = None
    if st is not None:
        runs.append([st, len(mask) - 1])
    runs = [r for r in runs if r[1] - r[0] + 1 >= min_len]
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r[:])
    return merged


def iou(a, b):
    """Intersection-over-union of two inclusive integer intervals."""
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union else 0.0


def match_events(gt_runs, pred_runs, threshold):
    """Greedy one-to-one matching of predicted events to GT events."""
    pairs = []
    for i, g in enumerate(gt_runs):
        for j, p in enumerate(pred_runs):
            v = iou(g, p)
            if v >= threshold:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_g, used_p = set(), set()
    ious = []
    for v, i, j in pairs:
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            ious.append(v)
    return len(used_g), len(used_p), ious


def event_metrics(ds, scores, gt_videos, policy="prevalence", iou_thr=0.5):
    """Pooled event precision/recall/F1 under a fixed detection policy."""
    gt_total = pred_total = matched = 0
    all_ious = []
    for s, gt in zip(scores, gt_videos):
        if not gt.any():
            continue
        f = np.repeat(np.asarray(s, dtype=np.float32), 16)
        if policy == "prevalence":
            k = int(gt.sum())
            if k <= 0:
                continue
            idx = np.argpartition(f, -k)[-k:]
            pred = np.zeros(len(f), dtype=bool)
            pred[idx] = True
        elif policy == "fixed05":
            pred = f >= 0.5
        else:
            raise ValueError(policy)
        g_runs = intervals(gt)
        p_runs = intervals(pred)
        m_g, m_p, ious = match_events(g_runs, p_runs, iou_thr)
        gt_total += len(g_runs)
        pred_total += len(p_runs)
        matched += m_g
        all_ious.extend(ious)
    precision = matched / pred_total if pred_total else 0.0
    recall = matched / gt_total if gt_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "policy": policy,
        "iou_threshold": iou_thr,
        "gt_events": gt_total,
        "predicted_events": pred_total,
        "matched_events": matched,
        "event_precision": round(precision, 4),
        "event_recall": round(recall, 4),
        "event_f1": round(f1, 4),
        "mean_matched_iou": round(float(np.mean(all_ious)), 4) if all_ious else 0.0,
        "fragmentation_ratio": round(pred_total / gt_total, 4) if gt_total else 0.0,
    }
