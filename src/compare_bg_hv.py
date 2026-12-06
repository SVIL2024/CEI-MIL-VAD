"""Compare BG-HV-CEI against cached CEI-MIL and CIMIL-v5 scores.

This script uses only cached per-video full-resolution scores, so no model
training is repeated. It produces the evidence table for the upgraded method.
"""
from __future__ import annotations

import argparse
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

import cimil
import supplemental_experiments as sup

OUT = PROJECT_ROOT / "results"


def load_scores(path, names):
    z = np.load(path)
    n = int(len(z["lengths"]))
    out = {name: [np.asarray(z[f"{name}__{i:04d}"], dtype=np.float32)
                  for i in range(n)] for name in names}
    return out, z["lengths"]


def make_bundle(ds, lens):
    gt = np.load(cimil.ROOT / "list" / cimil.CFG[ds]["gt"])
    offsets = np.concatenate([[0], np.cumsum(lens * 16)]).astype(np.int64)
    gt_videos = [(gt[offsets[i]:offsets[i + 1]] > 0.5).astype(np.uint8)
                 for i in range(len(lens))]
    return {"gt_global": gt, "fl_s": lens, "gt_videos": gt_videos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ucf", "xd"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out-name", default="bg_hv_compare.json")
    args = ap.parse_args()
    report = {"seed": args.seed, "results": {}}
    for ds in args.datasets:
        old, lens_old = load_scores(
            OUT / f"supplemental_scores_{ds}_seed{args.seed}.npz",
            ["teacher", "full", "no_event", "no_cf", "random_anchor"])
        new, lens_new = load_scores(
            OUT / f"bg_hv_scores_{ds}_seed{args.seed}.npz",
            ["teacher", "full", "no_hv", "no_cf"])
        assert np.array_equal(lens_old, lens_new), "score length mismatch"
        bundle = make_bundle(ds, lens_old)
        scores = {
            "teacher": old["teacher"],
            "CEI-MIL": old["full"],
            "CIMIL-v5": old["no_event"],
            "CEI no_cf": old["no_cf"],
            "Random anchor": old["random_anchor"],
            "BG-HV-CEI": new["full"],
            "BG-HV no_hv": new["no_hv"],
            "BG-HV no_cf": new["no_cf"],
        }
        pairs = {
            "bghv_vs_cei": (new["full"], old["full"]),
            "bghv_vs_nohv": (new["full"], new["no_hv"]),
            "bghv_vs_nocf": (new["full"], new["no_cf"]),
            "bghv_vs_v5": (new["full"], old["no_event"]),
            "nohv_vs_cei": (new["no_hv"], old["full"]),
        }
        entry = {
            "metrics": {k: sup.exact_metrics(ds, v) for k, v in scores.items()},
            "event_metrics": sup.event_table(ds, scores, bundle["gt_videos"]),
            "paired_video_bootstrap": {
                k: sup.paired_video_bootstrap(
                    ds, bundle, a, b, args.bootstrap, 2028 + args.seed)
                for k, (a, b) in pairs.items()
            },
            "calibration_controls": sup.calibration_controls(
                ds, old["no_event"], old["teacher"]),
        }
        report["results"][ds] = entry
        with open(OUT / args.out_name, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n{ds}")
        for k, v in entry["metrics"].items():
            print(f"  {k:14s} {sup.primary(ds, v):.4f}")
        for k, v in entry["paired_video_bootstrap"].items():
            print(f"  {k:14s} delta={v['mean_delta']:.5f} "
                  f"CI=[{v['ci95_low']:.5f},{v['ci95_high']:.5f}] "
                  f"p={v['two_sided_bootstrap_p']}")
    print("Wrote", OUT / args.out_name)


if __name__ == "__main__":
    main()
