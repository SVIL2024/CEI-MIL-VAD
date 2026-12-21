"""Bootstrap CIs for the anchor-coverage probe's event-F1 gaps (seed-0 caches).

Turns the probe's point estimates into decision-grade evidence:
  - paired video bootstrap (B=1000) of pooled prevalence-matched event F1
    @ IoU 0.5 for full-vs-random_anchor and full-vs-no_event,
    within covered / missed / all abnormal-video subsets, per dataset.

Exactness notes
  - The prevalence policy thresholds EACH video at its own annotation count,
    so per-video (n_gt_runs, n_pred_runs, matched) are resample-invariant.
    The bootstrap therefore sums precomputed per-video quantities over
    resampled indices -- identical in distribution to re-evaluating the
    pooled F1 on each resample, at negligible cost.
  - Run detection uses a vectorized intervals() verified equal (smoke test)
    to supplemental_experiments.intervals; matching reuses
    supplemental_experiments.match_events verbatim.
  - Point estimates are cross-checked against anchor_coverage_probe.json.

Read-only analysis: loads cached scores, writes one JSON. No training, no GPU.

Usage:
    python anchor_coverage_bootstrap.py
"""
from __future__ import annotations

import json

import numpy as np

import interval_metrics as im
from anchor_coverage_probe import (OUT, VARIANTS, FRAME_PER_SNIPPET,
                                   anchor_intervals, extract_anchor_runs,
                                   gt_frame_intervals, gt_snippet_mask,
                                   overlaps, to_snippet)

B = 1000
BASE_SEED = 2026
PAIRS = (("full", "random_anchor"), ("full", "no_event"))
SUBSETS = ("covered", "missed", "all")


def intervals_vec(mask, min_len=16, max_gap=16):
    """Vectorized equivalent of supplemental_experiments.intervals."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    pad = np.concatenate(([False], mask, [False])).astype(np.int8)
    d = np.diff(pad)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    if starts.size == 0:
        return []
    keep = (ends - starts + 1) >= min_len
    starts, ends = starts[keep], ends[keep]
    merged = []
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = e
        else:
            merged.append([int(s), int(e)])
    return merged


def f1_from_totals(gt_total, pred_total, matched):
    prec = matched / pred_total if pred_total else 0.0
    rec = matched / gt_total if gt_total else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def per_video_counts(frames, gt_mask):
    """(n_gt_runs, n_pred_runs, matched) for one video, prevalence policy."""
    k = int(gt_mask.sum())
    if k <= 0:
        return (0, 0, 0)
    idx = np.argpartition(frames, -k)[-k:]
    pred = np.zeros(len(frames), dtype=bool)
    pred[idx] = True
    g_runs = intervals_vec(gt_mask)
    p_runs = intervals_vec(pred)
    m_g, _m_p, _ious = im.match_events(g_runs, p_runs, 0.5)
    return (len(g_runs), len(p_runs), m_g)


def split_and_masks(ds, z):
    """Rebuild the probe's covered/missed split and per-video frame GT."""
    n = int(len(z["lengths"]))
    scores = {v: [np.asarray(z[f"{v}__{i:04d}"], dtype=np.float32)
                  for i in range(n)] for v in VARIANTS}
    gt_frames = gt_frame_intervals(ds)
    assert len(gt_frames) == n, f"{ds}: GT videos {len(gt_frames)} != {n}"
    gt_snip = [[to_snippet(iv) for iv in ss] for ss in gt_frames]
    abnormal = [i for i in range(n) if gt_snip[i]]
    covered, missed = [], []
    for i in abnormal:
        L = len(scores["teacher"][i])
        ivs = anchor_intervals(extract_anchor_runs(scores["teacher"][i]), L)
        hit = any(overlaps(iv, g) for iv in ivs for g in gt_snip[i])
        (covered if hit else missed).append(i)
    masks = {i: np.repeat(gt_snippet_mask(gt_snip[i],
                                          len(scores["full"][i])),
                          FRAME_PER_SNIPPET) for i in abnormal}
    frames = {v: {i: np.repeat(scores[v][i], FRAME_PER_SNIPPET).astype(np.float32)
                  for i in abnormal} for v in VARIANTS}
    return scores, abnormal, covered, missed, masks, frames


def boot_subset(counts, variants, rng):
    """Bootstrap F1 per variant from per-video (G, P, M) counts."""
    n = len(next(iter(counts.values())))
    arr = {v: np.asarray(counts[v], dtype=np.float64) for v in variants}
    f1s = {v: np.empty(B) for v in variants}
    for b in range(B):
        pick = rng.integers(0, n, n)
        for v in variants:
            g, p, m = arr[v][pick].sum(axis=0)
            f1s[v][b] = f1_from_totals(g, p, m)
    return f1s


def ci_of(deltas):
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_pos = float((deltas > 0).mean())
    p_neg = float((deltas < 0).mean())
    if p_pos == 0.0 and p_neg == 0.0:
        p = 1.0  # all deltas exactly zero -> no evidence either way
    else:
        p = min(1.0, 2 * min(p_pos, p_neg))
    return {"mean_delta": round(float(deltas.mean()), 5),
            "ci95_low": round(float(lo), 5),
            "ci95_high": round(float(hi), 5),
            "p_two_sided": round(p, 4)}


def analyze_ds(ds, z, seed):
    scores, abnormal, covered, missed, masks, frames = split_and_masks(ds, z)
    subsets_idx = {"covered": covered, "missed": missed, "all": abnormal}
    out = {"n_abnormal": len(abnormal), "n_covered": len(covered),
           "n_missed": len(missed), "subsets": {}}
    for name in SUBSETS:
        idx = subsets_idx[name]
        entry = {"n_videos": len(idx)}
        if not idx:
            entry["pairs"] = {f"{a}_vs_{b}": {"mean_delta": 0.0,
                                              "ci95_low": 0.0,
                                              "ci95_high": 0.0,
                                              "p_two_sided": 1.0}
                              for a, b in PAIRS}
            out["subsets"][name] = entry
            continue
        counts = {}
        point = {}
        for v in VARIANTS:
            per_vid = [per_video_counts(frames[v][i], masks[i]) for i in idx]
            counts[v] = per_vid
            g = sum(c[0] for c in per_vid)
            p = sum(c[1] for c in per_vid)
            m = sum(c[2] for c in per_vid)
            point[v] = round(f1_from_totals(g, p, m), 4)
        entry["point_event_f1"] = point
        rng = np.random.default_rng(seed)
        f1s = boot_subset(counts, VARIANTS, rng)
        pairs = {}
        for a, b in PAIRS:
            deltas = f1s[a] - f1s[b]
            pairs[f"{a}_vs_{b}"] = ci_of(deltas)
        # per-video paired matched-event counts, full vs random_anchor
        m_full = np.asarray([c[2] for c in counts["full"]])
        m_rand = np.asarray([c[2] for c in counts["random_anchor"]])
        entry["win_tie_loss_full_vs_random"] = {
            "win": int((m_full > m_rand).sum()),
            "tie": int((m_full == m_rand).sum()),
            "loss": int((m_full < m_rand).sum())}
        entry["pairs"] = pairs
        out["subsets"][name] = entry
    return out


def main():
    report = {
        "protocol": (
            "Paired video bootstrap (B=1000, resampling videos with "
            "replacement) of pooled prevalence-matched event F1 @ IoU 0.5 "
            "deltas on cached seed-0 scores. Per-video (gt_runs, pred_runs, "
            "matched) are resample-invariant under the per-video prevalence "
            "policy, so bootstrap sums precomputed counts -- identical in "
            "distribution to per-resample re-evaluation. Subsets and GT "
            "match anchor_coverage_probe.json (REBA intervals, frame/16)."),
        "B": B, "results": {},
    }
    seed = BASE_SEED
    for ds in ("ucf", "xd"):
        z = np.load(OUT / f"supplemental_scores_{ds}_seed0.npz")
        res = analyze_ds(ds, z, seed)
        seed += 100
        report["results"][ds] = res
        print(f"\n=== {ds}: abnormal={res['n_abnormal']} "
              f"covered={res['n_covered']} missed={res['n_missed']} ===")
        for name in SUBSETS:
            sub = res["subsets"][name]
            if sub["n_videos"] == 0:
                print(f"{name:8s} (empty)")
                continue
            pt = sub["point_event_f1"]
            print(f"{name:8s} point F1: " +
                  " ".join(f"{v}={pt[v]:.4f}" for v in VARIANTS))
            for key, ci in sub["pairs"].items():
                print(f"  {key:26s} delta={ci['mean_delta']:+.5f} "
                      f"CI95=[{ci['ci95_low']:+.5f},{ci['ci95_high']:+.5f}] "
                      f"p={ci['p_two_sided']:.4f}")
            wtl = sub.get("win_tie_loss_full_vs_random")
            if wtl:
                print(f"  full vs random per-video matched: "
                      f"win={wtl['win']} tie={wtl['tie']} loss={wtl['loss']}")
    # cross-check point estimates against the probe JSON
    probe_path = OUT / "anchor_coverage_probe.json"
    if probe_path.exists():
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
        for ds in ("ucf", "xd"):
            for name in SUBSETS:
                a = report["results"][ds]["subsets"][name].get("point_event_f1")
                b = probe["results"][ds]["subsets"][name]["full"].get("event_f1")
                if a is not None and b is not None:
                    diff = abs(a["full"] - b)
                    flag = "OK" if diff < 1e-9 else f"MISMATCH ({diff})"
                    print(f"cross-check {ds}/{name}/full: probe={b} "
                          f"bootstrap={a['full']} -> {flag}")
    path = OUT / "anchor_coverage_bootstrap.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nWrote", path)


if __name__ == "__main__":
    main()
