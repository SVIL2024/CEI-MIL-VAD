"""Causal Branch Screening (CBS): choose graph-branch weights from training ACE.

The screen uses causal effects estimated on the training split only.  If the
content-similarity branch has negligible ACE, it is suppressed; if the temporal
branch shows class-separated ACE, it is up-weighted.  The selected weights are
then evaluated once on the official test split.
"""
from __future__ import annotations

import argparse
import json
import pickle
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
from sklearn.metrics import average_precision_score, roc_auc_score

from causal_vad import (CausalVadCLIP, GT_FILE, OUT, PRIMARY, ROOT, TMP, UCF_MAP,
                        XD_MAP, chunks_from_item, get_prompt_text, make_dataset,
                        score_video, make_confound_vector)


def train_effects(ds):
    with open(TMP / f"{ds}_cal_bundle.pkl", "rb") as f:
        b = pickle.load(f)
    rows = []
    for i in range(len(b["scores"]["factual"])):
        f = np.asarray(b["scores"]["factual"][i])
        s = np.asarray(b["scores"]["sim_uniform"][i])
        t = np.asarray(b["scores"]["temp_shuffle"][i])
        c = np.asarray(b["scores"]["sim_cross"][i])
        rows.append([f.mean(), (f - s).mean(), (f - t).mean(), (f - c).mean()])
    X = np.array(rows)
    y = np.array(b["labels"], dtype=int)
    return X, y


def screen(X, y):
    sim_q90 = float(np.quantile(np.abs(X[:, 1]), 0.9))
    temp_sep = float(abs(X[y == 1, 2].mean() - X[y == 0, 2].mean()))
    suppress_sim = sim_q90 < 0.01
    boost_temp = temp_sep > 0.01
    w1 = 0.0 if suppress_sim else 1.0
    w2 = 1.5 if boost_temp else 1.0
    return {"sim_q90": sim_q90, "temp_sep": temp_sep,
            "suppress_sim": bool(suppress_sim), "boost_temp": bool(boost_temp),
            "w1": w1, "w2": w2}


@torch.no_grad()
def evaluate_weights(model, ds, device, prompts, w1, w2, tau1=None, alpha=None,
                     confound=None, max_videos=None):
    model.branch_w1 = float(w1)
    model.branch_w2 = float(w2)
    if tau1 is not None:
        model.dist_tau = float(tau1)
        model.dist_alpha = float(alpha)
        model.dist_tau2 = float(np.e)
    dataset = make_dataset(ds, "test")
    n = len(dataset)
    if max_videos:
        n = min(n, max_videos)
    scores = []
    for i in range(n):
        visual, label, length = dataset[i]
        visual, lengths = chunks_from_item(visual, length)
        if confound is not None:
            visual = visual + confound.to(visual.device)
        res = score_video(model, visual, lengths, prompts, device, ("factual",),
                          length=int(length))
        s = res["factual"]["p1"] if ds == "ucf" else res["factual"]["p2"]
        scores.append(s)
    score = np.repeat(np.concatenate(scores), 16)
    gt = np.load(ROOT / "list" / GT_FILE[ds])[: len(score)]
    key = PRIMARY[ds]
    if key == "auc1":
        val = float(roc_auc_score(gt, score))
    else:
        val = float(average_precision_score(gt, score))
    return {key: round(val, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ucf", "xd"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stress", action="store_true")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    report = {}
    for ds in args.datasets:
        X, y = train_effects(ds)
        decision = screen(X, y)
        print(ds, json.dumps(decision, indent=2), flush=True)
        model = CausalVadCLIP(ds, device)
        prompts = get_prompt_text(UCF_MAP if ds == "ucf" else XD_MAP)
        arms = {
            "baseline": (1.0, 1.0, None, None),
            "cbs": (decision["w1"], decision["w2"], None, None),
            "cbs_msdg": (decision["w1"], decision["w2"], 2.0, 0.5),
        }
        out = {"screen": decision, "arms": {}}
        for name, (w1, w2, tau1, alpha) in arms.items():
            out["arms"][name] = evaluate_weights(model, ds, device, prompts,
                                                 w1, w2, tau1, alpha)
            print(name, out["arms"][name], flush=True)
        if args.stress:
            out["stress"] = {}
            for a in (0.1, 0.2):
                vec = make_confound_vector(ds, a, seed=3)
                out["stress"][str(a)] = {
                    "baseline": evaluate_weights(model, ds, device, prompts,
                                                 1.0, 1.0, None, None, vec),
                    "cbs": evaluate_weights(model, ds, device, prompts,
                                            decision["w1"], decision["w2"],
                                            None, None, vec),
                }
        report[ds] = out
        del model
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "causal_screen_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Wrote", OUT / "causal_screen_results.json")


if __name__ == "__main__":
    main()
