"""Event-level check for the DSANet-teacher runs.

The frame-level metrics with a strong teacher are flat (0.8952 -> 0.8954), so
this asks the complementary question: does the event branch still change the
*interval* structure when the teacher is stronger? It rebuilds the CEI-MIL
bundle with the DSANet teacher, trains the full model and the teacher-only
ablation for one seed, and reports the prevalence-matched event metrics used in
the paper.
"""

from __future__ import annotations

import argparse
import json
import sys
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

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cimil  # noqa: E402
import cei_mil  # noqa: E402
from supplemental_experiments import event_metrics  # noqa: E402

ROOT = VADCLIP_ROOT
OUT = PROJECT_ROOT / "results"


def build_args(ds: str):
    settings = json.loads((OUT / f"cei_mil_dsanet_{ds}.json").read_text(
        encoding="utf-8"))["settings"]
    args = argparse.Namespace(**settings)
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.seed = 0
    args.teacher_tag = "dsanet"
    return args


def prepare(ds: str, args):
    Xtr, ytr, ltr, strtr = cimil.build_cache(ds, "train", args.T)
    Xte, yte, lte, strte = cimil.build_cache(ds, "test", args.T)
    key = "p1" if ds == "ucf" else "p2"

    tr_s, _, tstems = cimil.load_dsanet_teacher(ds, "train", key)
    te_s, te_len, teststems = cimil.load_dsanet_teacher(ds, "test", key)
    ttr = np.stack([cimil.sample_scores(s, args.T) for s in tr_s])
    tte = np.stack([cimil.sample_scores(s, args.T) for s in te_s])

    tr_map = {str(s): i for i, s in enumerate(strtr)}
    te_map = {str(s): i for i, s in enumerate(strte)}
    sel = np.asarray([tr_map[str(s)] for s in tstems], dtype=np.int64)
    selte = np.asarray([te_map[str(s)] for s in teststems], dtype=np.int64)
    ttr = cimil.smooth_valid(ttr, ltr[sel], args.teacher_smooth)
    tte = cimil.smooth_valid(tte, lte[selte], args.teacher_smooth)
    Xs, ys, ls = Xtr[sel], ytr[sel], ltr[sel]
    Xte2, lte2 = Xte[selte], lte[selte]
    scene = cimil.fit_scene_basis(Xs, ys, k=args.k, d=args.d, seed=args.seed)
    anchor_tr = cei_mil.pseudo_events(ttr, ls, n_events=args.n_events,
                                      smooth=args.teacher_smooth)
    anchor_te = cei_mil.pseudo_events(tte, lte2, n_events=args.n_events,
                                      smooth=args.teacher_smooth)

    fq_s = [np.asarray(s, dtype=np.float32)[:int(L)]
            for s, L in zip(te_s, te_len)]
    fl_s = np.asarray(te_len, dtype=np.int64)

    gt = np.load(ROOT / "list" / cimil.CFG[ds]["gt"])
    offs = np.concatenate([[0], np.cumsum(fl_s * 16)]).astype(np.int64)
    gt_videos = [(gt[offs[i]:offs[i + 1]] > 0.5).astype(np.uint8)
                 for i in range(len(fl_s))]
    return {
        "scene": scene, "anchor_tr": anchor_tr, "anchor_te": anchor_te,
        "train": (Xs, ys, ls, ttr), "test": (Xte2, lte2, tte),
        "fq_s": fq_s, "fl_s": fl_s, "gt_videos": gt_videos,
    }


def run(ds: str):
    args = build_args(ds)
    b = prepare(ds, args)
    Xte, lte, tte = b["test"]
    out = {}

    k = np.ones(args.full_smooth, dtype=np.float32) / args.full_smooth
    teacher_full = [np.convolve(np.asarray(s, np.float32), k, mode="same")
                    for s in b["fq_s"]]
    out["teacher"] = event_metrics(ds, teacher_full, b["gt_videos"],
                                   "prevalence", 0.5)

    for name, ablate in (("full", "full"), ("no_event", "no_event")):
        model = cei_mil.train_one(ds, args.seed, args, b["scene"], b["train"],
                                  b["anchor_tr"], ablate)
        deltas, scale = cei_mil.get_deltas(model, Xte, lte, args, b["scene"],
                                           b["anchor_te"], tte)
        scores = cimil.full_resolution_scores(b["fq_s"], b["fl_s"], lte,
                                              deltas, args.full_smooth)
        out[name] = event_metrics(ds, scores, b["gt_videos"], "prevalence", 0.5)
        out[name]["event_scale"] = round(float(scale), 4)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n=== {ds.upper()} event-level (DSANet teacher, seed {args.seed}) ===")
    print(f"{'variant':<12}{'P':>7}{'R':>7}{'F1':>7}{'frag':>7}{'mIoU':>7}")
    for name, m in out.items():
        print(f"{name:<12}{m['event_precision']:>7.4f}{m['event_recall']:>7.4f}"
              f"{m['event_f1']:>7.4f}{m['fragmentation_ratio']:>7.4f}"
              f"{m['mean_matched_iou']:>7.4f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ucf"])
    ap.add_argument("--out-name", default="dsanet_event_check.json")
    a = ap.parse_args()
    res = {ds: run(ds) for ds in a.datasets}
    (OUT / a.out_name).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\nwrote", OUT / a.out_name)
