"""Lightweight end-to-end VadCLIP head fine-tuning with scene interventions.

The CLIP backbone stays frozen; the temporal/graph head is trained with video
labels, cross-source scene-code rewriting, and group-balanced weighting.
Evaluation uses the same XD leave-source-out protocol as source_shift.py.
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
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sys import path as syspath

syspath.insert(0, str(VADCLIP_ROOT / "src"))
syspath.insert(0, str(GBC_ROOT / "src"))
syspath.insert(0, str(PROJECT_ROOT / "src"))

from utils.tools import get_batch_mask  # noqa: E402
import cimil  # noqa: E402
from causal_vad import (CausalVadCLIP, XD_MAP, chunks_from_item,
                        get_prompt_text, make_dataset)  # noqa: E402

ROOT = cimil.ROOT
FEAT = cimil.FEAT
OUT = cimil.OUT


def source_of(stem) -> str:
    return str(stem).split("__")[0]


def load_video_segments(ds, split, indices):
    """Return list of (segments BxTxD, lengths B) for each video index group."""
    dataset = make_dataset(ds, split)
    out = []
    for idxs in indices:
        segs, lens = [], []
        for i in idxs:
            visual, _, length = dataset[int(i)]
            visual, lengths = chunks_from_item(visual, int(length))
            segs.append(visual.float())
            lens.append(lengths)
        out.append((torch.cat(segs, dim=0), torch.cat(lens, dim=0)))
    return out


def model_scores(model, visual, lengths, prompts, device, temperature=1.0):
    visual = visual.to(device)
    lengths = lengths.to(device)
    pm = get_batch_mask(lengths, 256).to(device)
    model.cf_mode = "none"
    _, _, l2 = model(visual, pm, prompts, lengths)
    l2 = l2.reshape(l2.shape[0] * l2.shape[1], -1)
    p2 = 1.0 - (l2 / temperature).softmax(dim=-1)[:, 0]
    valid = torch.arange(len(p2), device=device) < int(lengths.sum())
    return p2, valid


def video_score(p2, valid, topk_ratio=0.1):
    v = p2[valid]
    if v.numel() == 0:
        return p2.mean() * 0.0
    k = max(1, int(v.numel() * topk_ratio))
    return torch.topk(v, k).values.mean()


def metric_from_scores(scores, gt_segments, indices):
    flat = np.repeat(np.concatenate([np.asarray(s, dtype=np.float32)
                                     for s in scores]), 16)
    gold = np.concatenate([gt_segments[int(i)] for i in indices])
    n = min(len(flat), len(gold))
    return {"auc": round(float(roc_auc_score(gold[:n], flat[:n])), 4),
            "ap": round(float(average_precision_score(gold[:n], flat[:n])), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-test-sources", type=int, default=40)
    ap.add_argument("--train-sources", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lambda-cf", type=float, default=0.2)
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--all-train", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = a.device if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    df = pd.read_csv(ROOT / "list" / "xd_CLIP_rgb.csv")
    groups = {}
    for i, p in enumerate(df["path"]):
        groups.setdefault(cimil.video_stem(str(p)), []).append(i)
    stems = list(groups.keys())
    sources = np.asarray([source_of(s) for s in stems])

    # Same held-out sources as source_shift.py for comparability.
    shift = json.loads((OUT / "source_shift_xd.json").read_text(encoding="utf-8"))
    held = set(shift["held_sources"])
    if a.all_train:
        held = set()
        train_src = sources
    else:
        train_src = np.asarray([s for s in sources if s not in held])
    tr_groups = {}
    for i, s in enumerate(train_src):
        tr_groups.setdefault(str(s), []).append(stems[i])
    cand = [s for s, v in tr_groups.items() if len(v) >= 20]
    chosen = rng.choice(np.asarray(cand, dtype=object),
                        size=min(a.train_sources, len(cand)), replace=False)
    train_stems = []
    for s in chosen:
        v = np.asarray(tr_groups[str(s)], dtype=object)
        lab = np.asarray([0 if str(df.iloc[groups[st][0]]["label"]).startswith("A")
                          else 1 for st in v])
        take = []
        for c in (0, 1):
            idx = np.where(lab == c)[0]
            k = min(a.per_class, len(idx))
            take.extend(rng.choice(idx, size=k, replace=False).tolist())
        train_stems.extend(v[np.sort(take)].tolist())
    train_videos = [groups[s] for s in train_stems]
    train_labels = np.asarray([0 if str(df.iloc[v[0]]["label"]).startswith("A")
                               else 1 for v in train_videos])
    train_sources = np.asarray([source_of(s) for s in train_stems])
    src_count = {s: int((train_sources == s).sum()) for s in np.unique(train_sources)}
    src_weight = np.asarray([1.0 / src_count[s] for s in train_sources])
    src_weight = src_weight / src_weight.mean()
    print(f"train videos {len(train_videos)} from {len(chosen)} sources",
          flush=True)
    videos = load_video_segments("xd", "train", train_videos)

    Xtr, ytr, ltr, strtr = cimil.build_cache("xd", "train", 4096)
    sel_sampled = np.asarray([np.where(strtr == s)[0][0] for s in train_stems])
    scene = cimil.fit_scene_basis(Xtr[sel_sampled], train_labels, k=8, d=8,
                                  seed=a.seed)
    mu = torch.as_tensor(scene["mu"], device=device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=device, dtype=torch.float32)
    means = np.asarray(Xtr[sel_sampled], dtype=np.float32).mean(axis=1)
    codes = (means - scene["mu"]) @ scene["U"]

    model = CausalVadCLIP("xd", device)
    model.branch_w1 = 0.0
    model.branch_w2 = 1.5
    model.dist_tau = 2.0
    model.dist_alpha = 0.5
    model.dist_tau2 = float(np.e)
    prompts = get_prompt_text(XD_MAP)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)

    t0 = time.time()
    for ep in range(a.epochs):
        order = rng.permutation(len(videos))
        total = 0.0
        for i in order:
            visual, lengths = videos[i]
            c = torch.as_tensor(codes[i], device=device, dtype=torch.float32)
            cands = np.where(train_sources != train_sources[i])[0]
            j = int(rng.choice(cands))
            c_cf = torch.as_tensor(codes[j], device=device, dtype=torch.float32)
            shift_vec = (c_cf - c) @ U.T
            visual_cf = visual.to(device) + shift_vec[None, None, :]

            p2, valid = model_scores(model, visual, lengths, prompts, device)
            p2_cf, valid_cf = model_scores(model, visual_cf, lengths, prompts,
                                           device)
            y = torch.tensor(float(train_labels[i]), device=device)
            w = float(src_weight[i])
            s1 = video_score(p2, valid)
            s2 = video_score(p2_cf, valid_cf)
            loss = w * (torch.nn.functional.binary_cross_entropy(
                s1.unsqueeze(0), y.unsqueeze(0)) +
                torch.nn.functional.binary_cross_entropy(
                    s2.unsqueeze(0), y.unsqueeze(0)))
            m = valid & valid_cf
            if m.sum() > 1:
                loss = loss + a.lambda_cf * torch.nn.functional.mse_loss(
                    p2_cf[m], p2[m].detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            total += float(loss.detach())
        if (ep + 1) % 2 == 0 or ep == 0:
            print(f"ep {ep+1}/{a.epochs} loss {total/len(videos):.4f}",
                  flush=True)

    # Evaluation on held-out sources.
    df_te = pd.read_csv(ROOT / "list" / "xd_CLIP_rgbtest.csv")
    te_groups = {}
    for i, p in enumerate(df_te["path"]):
        te_groups.setdefault(cimil.video_stem(str(p)), []).append(i)
    te_stems = ([s for s in te_groups if source_of(s) in held]
                if held else list(te_groups.keys()))
    te_idx = np.asarray([i for s in te_stems for i in te_groups[s]])
    te_videos = [te_groups[s] for s in te_stems]
    te_bundles = load_video_segments("xd", "test", te_videos)
    model.eval()
    scores = []
    with torch.no_grad():
        for visual, lengths in te_bundles:
            p2, valid = model_scores(model, visual, lengths, prompts, device)
            scores.append(p2[valid].cpu().numpy())

    fq_all, fl_all, fst_all = cimil.build_full_teacher_scores(
        "xd", "test", device, w1=0.0, w2=1.5, dist_tau=2.0,
        dist_alpha=0.5, tag="cbsms_full")
    fst_map = {str(s): i for i, s in enumerate(fst_all)}
    fsel = [fst_map[str(s)] for s in te_stems]
    teacher_scores = [np.asarray(fq_all[int(i)][:int(fl_all[int(i)])],
                                 dtype=np.float32) for i in fsel]

    Xte, yte, lte, stte = cimil.build_cache("xd", "test", 4096)
    gt = np.load(ROOT / "list" / "gt.npy")
    off = 0
    segs = []
    for L in lte:
        n = int(L) * 16
        segs.append(gt[off:off + n])
        off += n
    result = metric_from_scores(scores, segs, te_idx)
    fusions = {}
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        fused = [alpha * np.asarray(t, dtype=np.float32)
                 + (1.0 - alpha) * np.asarray(s, dtype=np.float32)
                 for t, s in zip(teacher_scores, scores)]
        fusions[str(alpha)] = metric_from_scores(fused, segs, te_idx)
    payload = {"settings": vars(a), "n_train_videos": len(videos),
               "n_test_videos": len(te_stems),
               "finetuned_head": result,
               "fusions": fusions,
               "seconds": round(time.time() - t0, 1)}
    p = OUT / ("e2e_head_finetune_xd_all.json" if a.all_train
               else "e2e_head_finetune_xd.json")
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                 encoding="utf-8")
    print("Wrote", p, result, flush=True)


if __name__ == "__main__":
    main()
