"""Source-shift diagnostic for CIMIL on XD-Violence.

The test videos are grouped by their movie/source id (the prefix before `__`).
A subset of sources is held out. The teacher, scene subspace, and student are
built only from the remaining sources, and evaluation is performed on unseen
sources. This exposes scene/source invariance that the standard split hides.
"""
from __future__ import annotations

import argparse
import json
import re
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

import cimil
from causal_vad import (CausalVadCLIP, UCF_MAP, XD_MAP, chunks_from_item,
                        get_prompt_text, make_dataset, score_video)

ROOT = cimil.ROOT
FEAT = cimil.FEAT
OUT = cimil.OUT


def source_of(stem) -> str:
    return str(stem).split("__")[0]


def stem_of(path: str) -> str:
    return re.sub(r"__\d+\.npy$", "", Path(path).name)


@torch.no_grad()
def teacher_for_stems(ds: str, split: str, stems, T: int, device,
                      w1: float, w2: float, tau: float | None,
                      alpha: float | None, tag: str, full: bool = False):
    """Compute VadCLIP teacher scores for an explicit ordered stem subset."""
    suffix = "full" if full else f"T{T}"
    path = FEAT / f"xd_source_{tag}_{suffix}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return z["scores"], z["stems"], (z["lengths"] if full else None)

    df = pd.read_csv(ROOT / "list" / cimil.CFG[ds][
        "train_csv" if split == "train" else "test_csv"])
    groups = {}
    for idx, p in enumerate(df["path"]):
        groups.setdefault(stem_of(str(p)), []).append(idx)

    model = CausalVadCLIP(ds, device)
    model.branch_w1 = float(w1)
    model.branch_w2 = float(w2)
    if tau is not None:
        model.dist_tau = float(tau)
        model.dist_alpha = float(alpha)
        model.dist_tau2 = float(np.e)
    prompts = get_prompt_text(UCF_MAP if ds == "ucf" else XD_MAP)
    dataset = make_dataset(ds, split)
    key = "p1" if ds == "ucf" else "p2"

    scores, lengths, kept = [], [], []
    for stem in stems:
        parts = []
        for idx in groups[str(stem)]:
            visual, _, length = dataset[int(idx)]
            visual, chunks = chunks_from_item(visual, int(length))
            res = score_video(model, visual, chunks, prompts, device,
                              ("factual",), length=int(length))
            parts.append(res["factual"][key])
        arr = np.concatenate(parts)
        if full:
            scores.append(arr.astype(np.float32))
            lengths.append(int(len(arr)))
        else:
            scores.append(cimil.sample_scores(arr, T).astype(np.float16))
        kept.append(stem)
    if full:
        np.savez_compressed(path, scores=np.asarray(scores, dtype=object),
                            lengths=np.asarray(lengths, dtype=np.int64),
                            stems=np.asarray(kept, dtype=object))
        return scores, np.asarray(kept, dtype=object), np.asarray(lengths)
    out = np.stack(scores)
    np.savez_compressed(path, scores=out, stems=np.asarray(kept, dtype=object))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, np.asarray(kept, dtype=object), None


def gt_segments(gt: np.ndarray, lengths, factor: int = 16):
    segs, off = [], 0
    for L in lengths:
        n = int(L) * factor
        segs.append(gt[off:off + n])
        off += n
    return segs


def selected_metric(scores, lengths, indices, all_segments):
    flat = np.repeat(np.concatenate([np.asarray(s, dtype=np.float32)
                                     for s in scores]), 16)
    gold = np.concatenate([all_segments[int(i)] for i in indices])
    n = min(len(flat), len(gold))
    flat, gold = flat[:n], gold[:n]
    return {
        "auc": round(float(roc_auc_score(gold, flat)), 4),
        "ap": round(float(average_precision_score(gold, flat)), 4),
    }


@torch.no_grad()
def infer(model, X, lengths, args, scene, teacher, use_residual):
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    ds = cimil.BagDataset(X, np.zeros(len(X)), lengths, teacher)
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    flags = argparse.Namespace(use_residual=bool(use_residual), use_cf=False,
                               use_grl=False, use_group=False, use_temp=False,
                               teacher_input=args.teacher_input)
    sampled, deltas = [], []
    for xb, _, lb, tb, _ in loader:
        xb, tb = xb.to(args.device), tb.to(args.device)
        xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1) if args.teacher_input else xb
        out = model(xin, xb.mean(dim=1), torch.zeros(len(xb), dtype=torch.long,
                    device=args.device), mu, U, flags, training=False,
                    lengths=lb)
        for i, L in enumerate(lb.tolist()):
            L = int(L)
            sampled.append(torch.sigmoid(out["logits"][i, :L]).cpu().numpy())
            deltas.append(out["delta"][i, :L].cpu().numpy())
    return sampled, deltas


def train_standalone(ds, seed, args, scene, cache, ablate="full",
                     lambda_cf=0.5, lambda_dro=0.5):
    """Source-invariant MIL with bounded counterfactual sufficiency and DRO."""
    cimil.set_seed(seed)
    X, y, lengths, _ = cache
    loader = DataLoader(cimil.BagDataset(X, y, lengths, None),
                        batch_size=args.batch_size, shuffle=True)
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    strata_all = torch.as_tensor(scene["strata"], device=args.device,
                                 dtype=torch.long)
    use_cf = ablate != "no_cf"
    use_grl = ablate != "no_grl"
    local = argparse.Namespace(use_residual=True, use_cf=use_cf,
                               use_grl=use_grl, use_group=False,
                               use_temp=False, teacher_input=False)
    model = cimil.CIMILModel(d_in=512, T=args.T, n_strata=args.k,
                             topk=args.topk, arch=args.arch,
                             teacher_input=False, residual_calib=False,
                             conv_kernel=args.conv_kernel).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for ep in range(args.epochs):
        p = ep / max(1, args.epochs - 1)
        local.grl_lambda = args.grl_lambda * (
            2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
        total, n = 0.0, 0
        for xb, yb, lb, _, bidx in loader:
            xb, yb = xb.to(args.device), yb.float().to(args.device)
            st = strata_all[bidx.to(args.device)]
            out = model(xb, xb.mean(dim=1), st, mu, U, local, lengths=lb)
            mask = ~out["padding_mask"]
            loss = F.binary_cross_entropy_with_logits(out["score"], yb)

            if use_cf:
                p1 = torch.sigmoid(out["logits"]).detach()
                cf_ce = (F.binary_cross_entropy(
                    torch.sigmoid(out["logits_cf"]), p1, reduction="none")
                    * mask).sum() / mask.float().sum().clamp(min=1)
                loss = loss + lambda_cf * cf_ce
                loss = loss + F.binary_cross_entropy_with_logits(
                    out["score_cf"], yb)

            if use_grl:
                loss = loss + F.cross_entropy(out["scene_logits"], st)

            per_video = F.binary_cross_entropy_with_logits(
                out["score"], yb, reduction="none")
            group_risks = []
            for g in torch.unique(st):
                m = st == g
                if int(m.sum()) > 1:
                    group_risks.append(per_video[m].mean())
            if group_risks:
                loss = loss + lambda_dro * torch.stack(group_risks).max()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach()) * len(yb)
            n += len(yb)
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  [xd {ablate} seed{seed}] ep {ep+1}/{args.epochs} "
                  f"loss {total/n:.4f}", flush=True)
    return model


def make_args(device, bag_offset=False, bag_offset_lambda=0.001,
              standalone=False):
    if standalone:
        return argparse.Namespace(
            device=device, T=4096, k=8, topk=1024, arch="conv", conv_kernel=31,
            teacher_input=False, residual_calib=False, residual_gate=False,
            bag_offset=False, bag_offset_lambda=0.001,
            epochs=20, batch_size=32, lr=1e-3,
            frame_lambda=0.0, video_lambda=1.0, cf_lambda=0.0,
            inv_lambda=0.01, temp_bce_lambda=0.0, temp_lambda=0.2,
            temp_margin=0.05, group_lambda=0.1, grl_lambda=0.5,
            delta_lambda=0.0, delta_center_lambda=0.0)
    return argparse.Namespace(
        device=device, T=4096, k=8, topk=1024, arch="conv", conv_kernel=31,
        teacher_input=True, residual_calib=True, residual_gate=False,
        bag_offset=bag_offset, bag_offset_lambda=bag_offset_lambda,
        epochs=15, batch_size=32, lr=1e-3,
        frame_lambda=0.1, video_lambda=1.0, cf_lambda=0.1,
        inv_lambda=0.2, temp_bce_lambda=0.0, temp_lambda=0.2,
        temp_margin=0.05, group_lambda=0.1, grl_lambda=0.5,
        delta_lambda=0.0, delta_center_lambda=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-test-sources", type=int, default=40)
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", nargs="+",
                    default=["full", "no_cf", "no_grl", "no_resid", "raw"])
    ap.add_argument("--source-strata", action="store_true")
    ap.add_argument("--train-sources", type=int, default=8)
    ap.add_argument("--bag-offset", action="store_true")
    ap.add_argument("--bag-offset-lambda", type=float, default=0.001)
    ap.add_argument("--standalone", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = a.device if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    T = 4096
    Xtr, ytr, ltr, strtr = cimil.build_cache("xd", "train", T)
    Xte, yte, lte, strte = cimil.build_cache("xd", "test", T)

    src_te = np.asarray([source_of(s) for s in strte])
    te_groups = {}
    for i, s in enumerate(src_te):
        te_groups.setdefault(s, []).append(i)
    rng = np.random.default_rng(a.seed)
    candidates = [s for s, idx in te_groups.items()
                  if len(idx) >= 3 and len(np.unique(yte[idx])) == 2]
    chosen = rng.choice(np.asarray(candidates, dtype=object),
                        size=min(a.n_test_sources, len(candidates)),
                        replace=False)
    held = set(chosen.tolist())
    te_idx = np.asarray([i for i, s in enumerate(src_te) if s in held])
    print(f"held-out sources {len(held)}, test videos {len(te_idx)}", flush=True)

    src_tr = np.asarray([source_of(s) for s in strtr])
    allowed = np.where(~np.isin(src_tr, list(held)))[0]
    source_codes = None
    train_tag = "train_N800"
    if a.source_strata:
        tr_groups = {}
        for i in allowed:
            tr_groups.setdefault(str(src_tr[i]), []).append(int(i))
        cand = [s for s, idx in tr_groups.items()
                if len(idx) >= 20 and len(np.unique(ytr[idx])) == 2]
        chosen_tr = rng.choice(np.asarray(cand, dtype=object),
                               size=min(a.train_sources, len(cand)),
                               replace=False)
        smap = {str(s): j for j, s in enumerate(chosen_tr)}
        per = max(2, a.n_train // max(1, len(chosen_tr)))
        parts, codes = [], []
        for s in chosen_tr:
            idx = np.asarray(tr_groups[str(s)])
            pos = idx[ytr[idx] == 1]
            neg = idx[ytr[idx] == 0]
            k = min(per // 2, len(pos), len(neg))
            parts.append(rng.choice(pos, size=k, replace=False))
            parts.append(rng.choice(neg, size=k, replace=False))
            codes.extend([smap[str(s)]] * (2 * k))
        sel = np.sort(np.concatenate(parts))
        order = np.argsort(np.concatenate(parts))
        source_codes = np.asarray(codes, dtype=np.int64)[order]
        train_tag = f"train_src{a.train_sources}"
        print(f"source-strata train sources {len(chosen_tr)} videos {len(sel)}",
              flush=True)
    else:
        pos = allowed[ytr[allowed] == 1]
        neg = allowed[ytr[allowed] == 0]
        n_each = min(a.n_train // 2, len(pos), len(neg))
        sel = np.sort(np.concatenate([
            rng.choice(pos, size=n_each, replace=False),
            rng.choice(neg, size=n_each, replace=False)]))
        print(f"train videos {len(sel)} balanced", flush=True)

    Xtr_s, ytr_s, ltr_s, strtr_s = Xtr[sel], ytr[sel], ltr[sel], strtr[sel]
    Xte_s, yte_s, lte_s, strte_s = Xte[te_idx], yte[te_idx], lte[te_idx], strte[te_idx]

    kw = dict(w1=0.0, w2=1.5, tau=2.0, alpha=0.5)
    if a.standalone:
        ttr = np.zeros((len(sel), T), dtype=np.float16)
        tte = np.zeros((len(te_idx), T), dtype=np.float16)
    else:
        ttr, ttr_stems, _ = teacher_for_stems(
            "xd", "train", strtr_s.tolist(), T, device, tag=train_tag, **kw)
        tte, tte_stems, _ = teacher_for_stems(
            "xd", "test", strte_s.tolist(), T, device, tag="test_held", **kw)
        assert list(ttr_stems) == list(strtr_s) and list(tte_stems) == list(strte_s)
        tte = cimil.smooth_valid(tte, lte_s, 5)
        ttr = cimil.smooth_valid(ttr, ltr_s, 5)

    fq_all, fl_all, fst_all = cimil.build_full_teacher_scores(
        "xd", "test", device, w1=0.0, w2=1.5, dist_tau=2.0,
        dist_alpha=0.5, tag="cbsms_full")
    fst_map = {str(s): i for i, s in enumerate(fst_all)}
    fsel = np.asarray([fst_map[str(s)] for s in strte_s])
    fq_s = [np.convolve(fq_all[int(i)][:int(fl_all[int(i)])],
                        np.ones(5) / 5, mode="same") for i in fsel]
    fl_s = fl_all[fsel]

    scene = cimil.fit_scene_basis(Xtr_s, ytr_s, k=8, d=8, seed=a.seed)
    if source_codes is not None:
        scene["strata"] = source_codes
    gt = np.load(ROOT / "list" / "gt.npy")
    seg_matched = gt_segments(gt, lte)
    seg_full = gt_segments(gt, fl_all)

    teacher_sampled = [s[:int(L)] for s, L in zip(tte, lte_s)]
    teacher_full = [s[:int(L)] for s, L in zip(fq_s, fl_s)]
    results = {"teacher_matched": selected_metric(teacher_sampled, lte_s,
                                                   te_idx, seg_matched),
               "teacher_full": selected_metric(teacher_full, fl_s,
                                                te_idx, seg_full)}

    args = make_args(device, bag_offset=a.bag_offset,
                     bag_offset_lambda=a.bag_offset_lambda,
                     standalone=a.standalone)
    cache = (Xtr_s, ytr_s, ltr_s, ttr)
    all_idx = te_idx
    for variant in a.variants:
        t0 = time.time()
        if a.standalone:
            model = train_standalone("xd", a.seed, args, scene, cache, variant)
        else:
            model, _ = cimil.train_one("xd", a.seed, args, scene, cache, variant)
        use_resid = variant not in ("raw", "no_resid")
        sampled, deltas = infer(model, Xte_s, lte_s, args, scene, tte,
                                use_resid)
        if a.standalone:
            full = []
            for s, sl, fl in zip(sampled, lte_s, fl_s):
                x = np.asarray(s, dtype=np.float32)[: int(sl)]
                idx = np.linspace(0, int(fl) - 1, len(x)).astype(np.int64)
                full.append(np.interp(np.arange(int(fl)), idx, x))
        else:
            full = cimil.full_resolution_scores(fq_s, fl_s, lte_s, deltas, 0)
        results[variant] = {
            "matched": selected_metric(sampled, lte_s, all_idx, seg_matched),
            "full": selected_metric(full, fl_s, all_idx, seg_full),
            "seconds": round(time.time() - t0, 1),
        }
        print(variant, results[variant], flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {"settings": vars(a), "held_sources": sorted(held),
               "n_test_videos": int(len(te_idx)), "results": results}
    suffix = "_source" if a.source_strata else ""
    if a.bag_offset:
        suffix += "_offset"
    if a.standalone:
        suffix += "_standalone"
    p = OUT / f"source_shift_xd{suffix}.json"
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                 encoding="utf-8")
    print("Wrote", p, flush=True)


if __name__ == "__main__":
    main()
