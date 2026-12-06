"""Supplemental evidence for the CEI-MIL paper.

This script adds four experiment families requested by reviewers:
  1. event-level interval metrics on the official temporal annotations;
  2. a fair SOTA comparison table built from CLIP-feature protocols;
  3. paired significance tests (three-seed tests and video bootstrap);
  4. trivial recalibration controls (temperature scaling, fixed smoothing,
     and random pseudo-event anchors).

Only video-level labels are used for training. Event annotations are used
exclusively for evaluation, as in the standard frame-level AUC/AP protocol.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import os

PROJECT_ROOT = Path(os.environ.get(
    "CEIMIL_ROOT", str(Path(__file__).resolve().parents[1])))
VADCLIP_ROOT = Path(os.environ.get(
    "VADCLIP_ROOT", str(PROJECT_ROOT / "third_party" / "VadCLIP-main")))
GBC_ROOT = Path(os.environ.get(
    "GBC_ROOT", str(PROJECT_ROOT / "third_party" / "GBC-VAD")))

import numpy as np
import torch
from scipy.stats import binomtest, ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

import cimil
import cei_mil

OUT = PROJECT_ROOT / "results"
ROOT = VADCLIP_ROOT

# Published results from the VadCLIP paper (Tables 1--2, arXiv:2308.11681v3).
# The paper states that all listed methods were retrained with the same
# released CLIP visual features, so this is a fair protocol-level comparison.
PUBLISHED_CLIP_SOTA = {
    "ucf": {
        "Sultani et al. + CLIP": 0.8414,
        "RTFM + CLIP": 0.8566,
        "DMU + CLIP": 0.8675,
        "UMIL + CLIP": 0.8675,
        "CLIP-TSA": 0.8758,
        "VadCLIP": 0.8802,
    },
    "xd": {
        "Sultani et al. + CLIP": 0.7518,
        "RTFM + CLIP": 0.7827,
        "DMU + CLIP": 0.8241,
        "CLIP-TSA": 0.8217,
        "VadCLIP": 0.8451,
    },
}
SOTA_SOURCE = "VadCLIP, arXiv:2308.11681v3, Tables 1-2; all methods use the same released CLIP features."


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def logit(x):
    x = np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(x / (1.0 - x))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ucf", "xd"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+",
                    default=["full", "no_event", "no_cf", "random_anchor"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--d", type=int, default=8)
    ap.add_argument("--n-events", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--topk", type=int, default=1024)
    ap.add_argument("--conv-kernel", type=int, default=31)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-teacher", type=int, default=800)
    ap.add_argument("--teacher-tag", default=None)
    ap.add_argument("--teacher-w1", type=float, default=0.0)
    ap.add_argument("--teacher-w2", type=float, default=1.5)
    ap.add_argument("--teacher-tau", type=float, default=2.0)
    ap.add_argument("--teacher-alpha", type=float, default=0.5)
    ap.add_argument("--teacher-smooth", type=int, default=5)
    ap.add_argument("--full-smooth", type=int, default=5)
    ap.add_argument("--video-lambda", type=float, default=1.0)
    ap.add_argument("--frame-lambda", type=float, default=0.1)
    ap.add_argument("--cf-lambda", type=float, default=0.1)
    ap.add_argument("--delta-lambda", type=float, default=0.0)
    ap.add_argument("--delta-center-lambda", type=float, default=1.0)
    ap.add_argument("--inv-lambda", type=float, default=0.2)
    ap.add_argument("--temp-lambda", type=float, default=0.2)
    ap.add_argument("--temp-bce-lambda", type=float, default=0.0)
    ap.add_argument("--temp-margin", type=float, default=0.05)
    ap.add_argument("--group-lambda", type=float, default=0.1)
    ap.add_argument("--grl-lambda", type=float, default=0.5)
    ap.add_argument("--alpha-lambda", type=float, default=0.5)
    ap.add_argument("--event-lambda", type=float, default=0.2)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=2026)
    ap.add_argument("--out-name", default="supplemental_results.json")
    ap.add_argument("--load-scores", action="store_true", default=False,
                    help="Reuse cached per-video scores instead of retraining.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.device = args.device if torch.cuda.is_available() else "cpu"
    return args


def prepare(ds, args):
    """Rebuild the exact CEI-MIL data bundle without training."""
    Xtr, ytr, ltr, strtr = cimil.build_cache(ds, "train", args.T)
    Xte, yte, lte, strte = cimil.build_cache(ds, "test", args.T)
    tag = args.teacher_tag or ("cbs15" if ds == "ucf" else "cbsms")
    tkw = cei_mil.teacher_kwargs(args, tag)
    ttr, tstems = cimil.build_teacher_scores(
        ds, "train", args.T, args.device, max_videos=args.n_teacher,
        tag=f"{tag}_N{args.n_teacher}", **tkw)
    tte, teststems = cimil.build_teacher_scores(
        ds, "test", args.T, args.device, tag=tag, **tkw)
    tr_map = {str(s): i for i, s in enumerate(strtr)}
    te_map = {str(s): i for i, s in enumerate(strte)}
    sel = np.asarray([tr_map[str(s)] for s in tstems], dtype=np.int64)
    selte = np.asarray([te_map[str(s)] for s in teststems], dtype=np.int64)
    ttr = cimil.smooth_valid(ttr, ltr[sel], args.teacher_smooth)
    tte = cimil.smooth_valid(tte, lte[selte], args.teacher_smooth)
    Xs, ys, ls = Xtr[sel], ytr[sel], ltr[sel]
    Xte, yte, lte = Xte[selte], yte[selte], lte[selte]
    scene = cimil.fit_scene_basis(Xs, ys, k=args.k, d=args.d, seed=args.seed)
    anchor_tr = cei_mil.pseudo_events(ttr, ls, n_events=args.n_events,
                                      smooth=args.teacher_smooth)
    anchor_te = cei_mil.pseudo_events(tte, lte, n_events=args.n_events,
                                      smooth=args.teacher_smooth)
    fq_all, fl_all, fst_all = cimil.build_full_teacher_scores(
        ds, "test", args.device, tag=f"{tag}_full",
        w1=args.teacher_w1, w2=args.teacher_w2,
        dist_tau=args.teacher_tau if tag == "cbsms" else None,
        dist_alpha=args.teacher_alpha if tag == "cbsms" else None)
    fst_map = {str(s): i for i, s in enumerate(fst_all)}
    fsel = np.asarray([fst_map[str(s)] for s in strte[selte]], dtype=np.int64)
    fq_s = [np.asarray(fq_all[int(i)], dtype=np.float32)[:int(fl_all[int(i)])]
            for i in fsel]
    fl_s = fl_all[fsel]
    gt = np.load(ROOT / "list" / cimil.CFG[ds]["gt"])
    offsets = np.concatenate([[0], np.cumsum(fl_s * 16)]).astype(np.int64)
    gt_videos = [(gt[offsets[i]:offsets[i + 1]] > 0.5).astype(np.uint8)
                 for i in range(len(fl_s))]
    return {
        "ds": ds,
        "scene": scene,
        "anchor_tr": anchor_tr,
        "anchor_te": anchor_te,
        "train_cache": (Xs, ys, ls, ttr),
        "test_cache": (Xte, yte, lte),
        "test_teacher": tte,
        "test_stems": strte[selte],
        "fq_s": fq_s,
        "fl_s": fl_s,
        "gt_videos": gt_videos,
        "gt_global": gt,
    }


def random_anchor(anchor, seed):
    """Completely re-time anchors while preserving their marginal statistics."""
    rng = np.random.default_rng(seed)
    a_mu, a_sig, a_tgt, a_valid = anchor
    mu = rng.uniform(0.02, 0.98, size=a_mu.shape).astype(np.float32)
    sig = a_sig[rng.permutation(len(a_sig))].astype(np.float32)
    tgt = a_tgt[rng.permutation(len(a_tgt))].astype(np.float32)
    return mu, sig, tgt, a_valid.copy()


def score_variant(model, bundle, args):
    Xte, yte, lte = bundle["test_cache"]
    deltas, scale = cei_mil.get_deltas(
        model, Xte, lte, args, bundle["scene"], bundle["anchor_te"], None)
    scores = cimil.full_resolution_scores(
        bundle["fq_s"], bundle["fl_s"], lte, deltas, args.full_smooth)
    return scores, float(scale)


def train_score_variant(bundle, variant, args):
    ablate = {"full": "full", "no_event": "no_event", "no_cf": "no_cf",
              "random_anchor": "full"}[variant]
    anchor = (bundle["anchor_tr"] if variant != "random_anchor"
              else random_anchor(bundle["anchor_tr"], args.seed + 991))
    model = cei_mil.train_one(
        bundle["ds"], args.seed, args, bundle["scene"],
        bundle["train_cache"], anchor, ablate)
    scores, scale = score_variant(model, bundle, args)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scores, scale


def exact_metrics(ds, scores):
    flat = np.repeat(np.concatenate(scores), 16)
    gt = bundle_gt(ds)
    n = min(len(flat), len(gt))
    flat, gt = flat[:n], gt[:n]
    return {
        "auc1": round(float(roc_auc_score(gt, flat)), 4),
        "ap1": round(float(average_precision_score(gt, flat)), 4),
    }


_BUNDLE_GT = {}


def bundle_gt(ds):
    if ds not in _BUNDLE_GT:
        _BUNDLE_GT[ds] = np.load(ROOT / "list" / cimil.CFG[ds]["gt"])
    return _BUNDLE_GT[ds]


def primary(ds, metrics):
    return metrics["auc1"] if ds == "ucf" else metrics["ap1"]


def smooth_scores(scores, window):
    if window <= 1:
        return scores
    k = np.ones(int(window), dtype=np.float32) / int(window)
    return [np.convolve(np.asarray(s, dtype=np.float32), k, mode="same")
            for s in scores]


def temperature_scores(scores, temp):
    return [sigmoid(logit(s) / float(temp)) for s in scores]


def calibration_controls(ds, baseline, teacher):
    out = {"temperature": {}, "smoothing": {}}
    for t in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        m = exact_metrics(ds, temperature_scores(baseline, t))
        out["temperature"][f"{t:g}"] = m
    for w in (1, 5, 11, 21, 41):
        out["smoothing"][f"w{w}"] = exact_metrics(ds, smooth_scores(baseline, w))
    best_t = max(out["temperature"], key=lambda k: primary(ds, out["temperature"][k]))
    best_w = max(out["smoothing"], key=lambda k: primary(ds, out["smoothing"][k]))
    out["oracle_best_temperature"] = best_t
    out["oracle_best_smoothing"] = best_w
    out["oracle_best_temperature_value"] = primary(ds, out["temperature"][best_t])
    out["oracle_best_smoothing_value"] = primary(ds, out["smoothing"][best_w])
    return out


def intervals(mask, min_len=16, max_gap=16):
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
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union else 0.0


def match_events(gt_runs, pred_runs, threshold):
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


def event_table(ds, scores_by_variant, gt_videos):
    out = {}
    for name, scores in scores_by_variant.items():
        out[name] = {
            "prevalence": event_metrics(ds, scores, gt_videos, "prevalence", 0.5),
            "fixed05": event_metrics(ds, scores, gt_videos, "fixed05", 0.5),
            "prevalence_iou03": event_metrics(ds, scores, gt_videos, "prevalence", 0.3),
        }
    return out


def block_labels(ds, bundle):
    gt = bundle["gt_global"]
    blocks = gt.reshape(-1, 16)
    # Use majority vote for the bootstrap approximation; the exact metrics
    # above still use the original frame-level annotations.
    flat = np.asarray([(b.mean() >= 0.5).astype(np.int64) for b in blocks],
                      dtype=np.int64)
    lens = np.asarray(bundle["fl_s"], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    return [flat[offsets[i]:offsets[i + 1]] for i in range(len(lens))]


def weighted_metric(y, s, w, ds):
    return {
        "auc1": float(roc_auc_score(y, s, sample_weight=w)),
        "ap1": float(average_precision_score(y, s, sample_weight=w)),
    }


def paired_video_bootstrap(ds, bundle, a, b, n_boot, seed):
    y = block_labels(ds, bundle)
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = []
    vals_a, vals_b = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sa = np.concatenate([a[i] for i in idx])
        sb = np.concatenate([b[i] for i in idx])
        yy = np.concatenate([y[i] for i in idx])
        ww = np.full(len(yy), 16.0, dtype=np.float32)
        ma = weighted_metric(yy, sa, ww, ds)
        mb = weighted_metric(yy, sb, ww, ds)
        vals_a.append(primary(ds, ma))
        vals_b.append(primary(ds, mb))
        diffs.append(primary(ds, ma) - primary(ds, mb))
    diffs = np.asarray(diffs, dtype=np.float64)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_pos = float((diffs > 0).mean())
    p_neg = float((diffs < 0).mean())
    return {
        "n_boot": int(n_boot),
        "mean_delta": round(float(diffs.mean()), 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "p_delta_gt_zero": round(p_pos, 4),
        "two_sided_bootstrap_p": round(min(1.0, 2 * min(p_pos, p_neg)), 4),
        "bootstrap_a_mean": round(float(np.mean(vals_a)), 5),
        "bootstrap_b_mean": round(float(np.mean(vals_b)), 5),
    }


def seed_level_tests(ds, cei):
    entry = cei["results"][ds]
    seeds = entry.get("seeds", {})
    out = {}
    for variant in ("no_event", "no_cf"):
        diffs = []
        for info in seeds.values():
            diffs.append(primary(ds, info["full_metrics"]) -
                         primary(ds, info["ablations"][variant]["full_metrics"]))
        diffs = np.asarray(diffs, dtype=np.float64)
        n = len(diffs)
        wins = int((diffs > 0).sum())
        sign_p = float(binomtest(wins, n, 0.5).pvalue) if n else 1.0
        try:
            t_p = float(ttest_rel(
                [primary(ds, i["full_metrics"]) for i in seeds.values()],
                [primary(ds, i["ablations"][variant]["full_metrics"])
                 for i in seeds.values()]).pvalue)
        except Exception:
            t_p = float("nan")
        try:
            w_p = float(wilcoxon(diffs, method="exact").pvalue)
        except Exception:
            w_p = float("nan")
        out[variant] = {
            "n_seeds": n,
            "wins": wins,
            "mean_delta": round(float(diffs.mean()), 5) if n else 0.0,
            "sign_test_p": round(sign_p, 4),
            "paired_t_p": None if math.isnan(t_p) else round(t_p, 4),
            "wilcoxon_p": None if math.isnan(w_p) else round(w_p, 4),
        }
    return out


def save_scores(ds, seed, scores_by_variant, lens):
    path = OUT / f"supplemental_scores_{ds}_seed{seed}.npz"
    payload = {}
    for name, scores in scores_by_variant.items():
        for i, s in enumerate(scores):
            payload[f"{name}__{i:04d}"] = np.asarray(s, dtype=np.float32)
    payload["lengths"] = np.asarray(lens, dtype=np.int64)
    np.savez_compressed(path, **payload)
    return str(path)


def load_scores(ds, seed, names):
    path = OUT / f"supplemental_scores_{ds}_seed{seed}.npz"
    z = np.load(path)
    n = int(len(z["lengths"]))
    scores = {}
    for name in names:
        scores[name] = [np.asarray(z[f"{name}__{i:04d}"], dtype=np.float32)
                        for i in range(n)]
    return scores, str(path)


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cei = {
        "ucf": json.loads((OUT / "cei_mil_ucf.json").read_text(encoding="utf-8")),
        "xd": json.loads((OUT / "cei_mil_xd.json").read_text(encoding="utf-8")),
    }
    report = {
        "settings": vars(args),
        "published_clip_sota": {"source": SOTA_SOURCE, "results": PUBLISHED_CLIP_SOTA},
        "results": {},
    }
    for seed in args.seeds:
        args.seed = seed
        for ds in args.datasets:
            t0 = time.time()
            print(f"\n===== {ds} seed {seed} supplemental =====", flush=True)
            bundle = prepare(ds, args)
            cache_exists = (OUT / f"supplemental_scores_{ds}_seed{seed}.npz").exists()
            if args.load_scores and cache_exists:
                names = ["teacher"] + list(args.variants)
                scores, score_path = load_scores(ds, seed, names)
                scales = {k: 0.0 for k in scores}
                print(f"  loaded cached scores from {score_path}", flush=True)
            else:
                scores = {}
                scales = {}
                teacher = cimil.full_resolution_scores(
                    bundle["fq_s"], bundle["fl_s"], bundle["test_cache"][2],
                    [np.zeros(len(d), dtype=np.float32) for d in bundle["fq_s"]],
                    args.full_smooth)
                scores["teacher"] = teacher
                scales["teacher"] = 0.0
                for variant in args.variants:
                    s, e = train_score_variant(bundle, variant, args)
                    scores[variant] = s
                    scales[variant] = e
                    print(f"  {variant}: {exact_metrics(ds, s)} "
                          f"event_scale={e:.4f}", flush=True)
            teacher = scores["teacher"]
            base = scores.get("no_event", teacher)
            controls = calibration_controls(ds, base, teacher)
            entry = {
                "seconds": round(time.time() - t0, 1),
                "metrics": {k: exact_metrics(ds, v) for k, v in scores.items()},
                "event_scale": {k: round(v, 4) for k, v in scales.items()},
                "event_metrics": event_table(ds, scores, bundle["gt_videos"]),
                "calibration_controls": controls,
                "scores_file": (score_path if args.load_scores else
                                save_scores(ds, seed, scores, bundle["fl_s"])),
                "seed_level_tests": seed_level_tests(ds, cei[ds]),
            }
            boot_pairs = {}
            if "full" in scores:
                for other in ("no_event", "no_cf", "random_anchor"):
                    if other in scores:
                        boot_pairs[f"full_vs_{other}"] = paired_video_bootstrap(
                            ds, bundle, scores["full"], scores[other],
                            args.bootstrap, args.bootstrap_seed + seed)
                best_t = controls["oracle_best_temperature"]
                best_w = controls["oracle_best_smoothing"]
                boot_pairs["full_vs_oracle_temperature"] = paired_video_bootstrap(
                    ds, bundle, scores["full"],
                    temperature_scores(base, float(best_t)),
                    args.bootstrap, args.bootstrap_seed + seed + 1)
                boot_pairs["full_vs_oracle_smoothing"] = paired_video_bootstrap(
                    ds, bundle, scores["full"],
                    smooth_scores(base, int(best_w.replace("w", ""))),
                    args.bootstrap, args.bootstrap_seed + seed + 2)
            entry["paired_video_bootstrap"] = boot_pairs
            report["results"].setdefault(ds, {})[str(seed)] = entry
            with open(OUT / args.out_name, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"  done in {entry['seconds']}s; bootstrap={len(boot_pairs)} pairs",
                  flush=True)
    print("Wrote", OUT / args.out_name, flush=True)


if __name__ == "__main__":
    main()
