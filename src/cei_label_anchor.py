"""Test label-aware pseudo-event targets on top of the unchanged CEI-MIL model.

Two weak-supervision variants:
  mask: ignore pseudo-event anchors extracted from normal training videos;
  zero: keep those anchors but force their intensity target to zero.
No other component is changed, so any gain isolates anchor-target selection.
"""
from __future__ import annotations

import argparse
import json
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

import cimil
import cei_mil
import supplemental_experiments as sup

OUT = PROJECT_ROOT / "results"


def apply_mode(anchor, y, mode):
    mu, sig, tgt, valid = anchor
    tgt, valid = tgt.copy(), valid.copy()
    normal = np.asarray(y) == 0
    if mode == "mask":
        valid[normal] = 0.0
    elif mode == "zero":
        tgt[normal] = 0.0
    else:
        raise ValueError(mode)
    return mu, sig, tgt, valid


def save_scores(ds, seed, mode, scores):
    path = OUT / f"cei_label_anchor_{mode}_{ds}_seed{seed}.npz"
    payload = {}
    for i, s in enumerate(scores):
        payload[f"full__{i:04d}"] = np.asarray(s, dtype=np.float32)
    np.savez_compressed(path, **payload)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ucf", "xd"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--modes", nargs="+", default=["mask", "zero"])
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
    ap.add_argument("--out-name", default="cei_label_anchor_results.json")
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.device = args.device if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / args.out_name
    if args.resume and path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        report["settings"] = vars(args)
    else:
        report = {"settings": vars(args), "results": {}}
    for seed in args.seeds:
        args.seed = seed
        for ds in args.datasets:
            t0 = time.time()
            print(f"\n===== {ds} seed {seed} label-aware anchors =====", flush=True)
            bundle = sup.prepare(ds, args)
            Xte, yte, lte = bundle["test_cache"]
            for mode in args.modes:
                anchor = apply_mode(bundle["anchor_tr"],
                                    bundle["train_cache"][1], mode)
                model = cei_mil.train_one(
                    ds, seed, args, bundle["scene"], bundle["train_cache"],
                    anchor, "full")
                deltas, scale = cei_mil.get_deltas(
                    model, Xte, lte, args, bundle["scene"],
                    bundle["anchor_te"], bundle["test_teacher"])
                scores = cimil.full_resolution_scores(
                    bundle["fq_s"], bundle["fl_s"], lte, deltas,
                    args.full_smooth)
                metrics = sup.exact_metrics(ds, scores)
                print(f"  {mode}: {metrics} event_scale={scale:.4f}", flush=True)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                entry = {
                    "metrics": metrics,
                    "event_f1": sup.event_metrics(
                        ds, scores, bundle["gt_videos"], "prevalence", 0.5),
                    "event_scale": round(float(scale), 4),
                    "scores_file": save_scores(ds, seed, mode, scores),
                }
                report["results"].setdefault(ds, {}).setdefault(str(seed), {})[mode] = entry
                path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                encoding="utf-8")
            print(f"  done in {round(time.time()-t0,1)}s", flush=True)
    print("Wrote", path, flush=True)


if __name__ == "__main__":
    main()
