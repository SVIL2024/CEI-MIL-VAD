"""CIMIL with a causal noisy-OR video likelihood.

This keeps the validated CIMIL teacher-anchored residual and adds a noisy-OR
video-level likelihood so that the video label is matched by the existence
semantics of frame anomalies rather than only by top-k MIL aggregation.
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import cimil

OUT = cimil.OUT


def noisy_video(logits, mask, n_segments=0):
    """Noisy-OR video probability from frame logits and a valid-frame mask.

    With n_segments=0 this is the frame-normalized geometric survival. With
    n_segments>0 the video is split into equipopulated temporal segments, each
    segment is represented by its maximum logit, and the noisy-OR is taken
    over segment-level events. The latter matches the "at least one anomalous
    segment" semantics without diluting evidence over all frames.
    """
    if int(n_segments) <= 0:
        log_p0 = (F.logsigmoid(-logits) * mask).sum(dim=1) / \
            mask.float().sum(dim=1).clamp(min=1.0)
        return (1.0 - torch.exp(log_p0)).clamp(1e-6, 1.0 - 1e-6)

    B, T = logits.shape
    lengths = mask.float().sum(dim=1).clamp(min=1.0)
    pos = torch.arange(T, device=logits.device, dtype=torch.float32)[None, :]
    seg_ids = torch.floor(pos * int(n_segments) / lengths[:, None]).long()
    seg_ids = seg_ids.clamp(0, int(n_segments) - 1)
    seg_logits = torch.full((B, int(n_segments)), -1e4, device=logits.device,
                            dtype=logits.dtype)
    for j in range(int(n_segments)):
        take = (seg_ids == j) & mask
        vals = logits.masked_fill(~take, -1e4)
        seg_logits[:, j] = vals.max(dim=1).values
    log_p0 = F.logsigmoid(-seg_logits).sum(dim=1) / float(n_segments)
    return (1.0 - torch.exp(log_p0)).clamp(1e-6, 1.0 - 1e-6)


def train_one_no(ds, seed, args, scene, cache, ablate="full"):
    cimil.set_seed(seed)
    X, y, lengths, teacher = cache
    loader = DataLoader(cimil.BagDataset(X, y, lengths, teacher),
                        batch_size=args.batch_size, shuffle=True)
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    flags = dict(use_residual=True, use_cf=True, use_grl=True,
                 use_group=True, use_temp=True)
    if ablate == "raw":
        flags = dict(use_residual=False, use_cf=False, use_grl=False,
                     use_group=False, use_temp=False)
    elif ablate == "no_cf":
        flags["use_cf"] = False
    elif ablate == "no_grl":
        flags["use_grl"] = False
    elif ablate == "no_noisy":
        args = argparse.Namespace(**vars(args))
        args.no_lambda = 0.0
        args.no_cf_lambda = 0.0
        args.no_inv_lambda = 0.0
    local = argparse.Namespace(**vars(args))
    for k, v in flags.items():
        setattr(local, k, v)
    # A true likelihood replacement removes the top-k video BCE. The no_noisy
    # ablation keeps it, so the comparison isolates the video likelihood.
    if getattr(args, "replace_video", False) and ablate != "no_noisy":
        local.video_lambda = 0.0

    model = cimil.CIMILModel(
        d_in=513 if args.teacher_input else 512, T=args.T,
        n_strata=args.k, topk=args.topk, arch=args.arch,
        teacher_input=args.teacher_input, residual_calib=args.residual_calib,
        residual_gate=args.residual_gate, conv_kernel=args.conv_kernel,
        bag_offset=args.bag_offset).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    strata_all = torch.as_tensor(scene["strata"], device=args.device)

    for ep in range(args.epochs):
        p = ep / max(1, args.epochs - 1)
        local.grl_lambda = args.grl_lambda * (
            2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
        total, n = 0.0, 0
        for xb, yb, lb, tb, bidx in loader:
            xb, yb, tb = xb.to(args.device), yb.to(args.device), tb.to(args.device)
            st = strata_all[bidx.to(args.device)]
            raw_mean = xb.mean(dim=1)
            xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1) if local.teacher_input else xb
            out = model(xin, raw_mean, st, mu, U, local, lengths=lb)
            loss, _ = cimil.causal_loss(out, yb, st, local, tb, lb)
            if args.no_lambda > 0 or args.no_cf_lambda > 0 or args.no_inv_lambda > 0:
                mask = ~out["padding_mask"]
                video_no = noisy_video(out["logits"], mask, args.n_segments)
                if args.no_lambda > 0:
                    loss = loss + args.no_lambda * F.binary_cross_entropy(
                        video_no, yb.float())
                if (local.use_cf and "logits_cf" in out and
                        (args.no_cf_lambda > 0 or args.no_inv_lambda > 0)):
                    video_no_cf = noisy_video(out["logits_cf"], mask,
                                              args.n_segments)
                    if args.no_cf_lambda > 0:
                        loss = loss + args.no_cf_lambda * F.binary_cross_entropy(
                            video_no_cf, yb.float())
                    if args.no_inv_lambda > 0:
                        loss = loss + args.no_inv_lambda * (
                            video_no - video_no_cf).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach()) * len(yb)
            n += len(yb)
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  [{ds} {ablate} seed{seed}] ep {ep+1}/{args.epochs} "
                  f"loss {total/n:.4f}", flush=True)
    return model


@torch.no_grad()
def predict_deltas_cf(model, X, lengths, args, scene, teacher, strata,
                      seed=1234):
    """Residual under cross-stratum scene-code rewriting at inference."""
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    if teacher is None:
        teacher = np.zeros((len(X), X.shape[1]), dtype=np.float32)
    ds = cimil.BagDataset(X, np.zeros(len(X)), lengths, teacher)
    loader = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False)
    st_all = torch.as_tensor(strata, device=args.device, dtype=torch.long)
    torch.manual_seed(seed)
    outs = []
    for xb, _, lb, tb, bidx in loader:
        xb = xb.to(args.device)
        tb = tb.to(args.device)
        st = st_all[bidx.to(args.device)]
        xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1) if args.teacher_input else xb
        flags = argparse.Namespace(use_residual=True, use_cf=True,
                                   use_grl=False, use_group=False,
                                   use_temp=False, teacher_input=args.teacher_input)
        out = model(xin, xb.mean(dim=1), st, mu, U, flags, training=False)
        total = out["delta_cf"]
        if getattr(args, "bag_offset", False):
            anchor = torch.logit(tb.clamp(1e-4, 1 - 1e-4))
            bag_off = (out["logits"] - anchor - out["delta"]).mean(
                dim=1, keepdim=True)
            total = total + bag_off
        for i, L in enumerate(lb.tolist()):
            outs.append(total[i, : int(L)].cpu().numpy())
    return outs


def run_dataset(ds, args):
    t0 = time.time()
    Xtr, ytr, ltr, strtr = cimil.build_cache(ds, "train", args.T)
    Xte, yte, lte, strte = cimil.build_cache(ds, "test", args.T)
    tag = args.teacher_tag or ("cbs15" if ds == "ucf" else "cbsms")
    ttr, tstems = cimil.build_teacher_scores(
        ds, "train", args.T, args.device, max_videos=args.n_teacher,
        tag=f"{tag}_N{args.n_teacher}")
    tte, teststems = cimil.build_teacher_scores(
        ds, "test", args.T, args.device, tag=tag)
    tr_map = {str(s): i for i, s in enumerate(strtr)}
    te_map = {str(s): i for i, s in enumerate(strte)}
    sel = np.asarray([tr_map[str(s)] for s in tstems], dtype=np.int64)
    selte = np.asarray([te_map[str(s)] for s in teststems], dtype=np.int64)
    ttr = cimil.smooth_valid(ttr, ltr[sel], args.teacher_smooth)
    tte = cimil.smooth_valid(tte, lte[selte], args.teacher_smooth)
    Xs, ys, ls = Xtr[sel], ytr[sel], ltr[sel]
    Xte, lte = Xte[selte], lte[selte]
    scene = cimil.fit_scene_basis(Xs, ys, k=args.k, d=args.d, seed=args.seed)
    means_te = np.asarray(Xte, dtype=np.float32).mean(axis=1)
    strata_te = scene["km"].predict(means_te).astype(np.int64)

    kw = dict(w1=args.teacher_w1, w2=args.teacher_w2)
    if tag == "cbsms":
        kw.update(dist_tau=args.teacher_tau, dist_alpha=args.teacher_alpha)
    fq_all, fl_all, fst_all = cimil.build_full_teacher_scores(
        ds, "test", args.device, tag=f"{tag}_full", **kw)
    fst_map = {str(s): i for i, s in enumerate(fst_all)}
    fsel = [fst_map[str(s)] for s in strte[selte]]
    fq_s = [np.convolve(np.asarray(fq_all[int(i)], dtype=np.float32)[
            : int(fl_all[int(i)])], np.ones(args.full_smooth) /
            args.full_smooth, mode="same") for i in fsel]
    fl_s = fl_all[fsel]

    def evaluate(model):
        scores = cimil.predict_scores(model, Xte, lte, args, scene, teacher=tte)
        deltas = cimil.predict_deltas(model, Xte, lte, args, scene, teacher=tte)
        full = cimil.full_resolution_scores(fq_s, fl_s, lte, deltas,
                                            args.full_smooth)
        full_metrics = cimil.frame_metric(ds, full, args)
        deltas_cf = predict_deltas_cf(model, Xte, lte, args, scene, tte,
                                      strata_te)
        full_cf = cimil.full_resolution_scores(fq_s, fl_s, lte, deltas_cf,
                                               args.full_smooth)
        cf_metrics = cimil.frame_metric(ds, full_cf, args)
        return {"metrics": cimil.frame_metric(ds, scores, args),
                "full_metrics": full_metrics,
                "cf_full_metrics": cf_metrics,
                "cf_drop": round(float(cimil.primary(full_metrics, ds) -
                                       cimil.primary(cf_metrics, ds)), 4)}

    result = {"seeds": {}, "ablations": {}}
    model = train_one_no(ds, args.seed, args, scene, (Xs, ys, ls, ttr), "full")
    result["seeds"][str(args.seed)] = evaluate(model)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for ab in args.ablate:
        if ab == "full":
            continue
        model = train_one_no(ds, args.seed, args, scene, (Xs, ys, ls, ttr), ab)
        result["ablations"][ab] = evaluate(model)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result["seconds"] = round(time.time() - t0, 1)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ucf", "xd"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--d", type=int, default=8)
    ap.add_argument("--topk", type=int, default=1024)
    ap.add_argument("--arch", default="conv")
    ap.add_argument("--conv-kernel", type=int, default=31)
    ap.add_argument("--teacher-input", action="store_true", default=True)
    ap.add_argument("--residual-calib", action="store_true", default=True)
    ap.add_argument("--residual-gate", action="store_true", default=False)
    ap.add_argument("--bag-offset", action="store_true", default=False)
    ap.add_argument("--bag-offset-lambda", type=float, default=0.001)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-teacher", type=int, default=800)
    ap.add_argument("--teacher-tag", default=None)
    ap.add_argument("--teacher-w1", type=float, default=0.0)
    ap.add_argument("--teacher-w2", type=float, default=1.5)
    ap.add_argument("--teacher-tau", type=float, default=2.0)
    ap.add_argument("--teacher-alpha", type=float, default=0.5)
    ap.add_argument("--teacher-smooth", type=int, default=5)
    ap.add_argument("--full-smooth", type=int, default=5)
    ap.add_argument("--frame-lambda", type=float, default=0.1)
    ap.add_argument("--video-lambda", type=float, default=1.0)
    ap.add_argument("--cf-lambda", type=float, default=0.1)
    ap.add_argument("--temp-bce-lambda", type=float, default=0.0)
    ap.add_argument("--delta-lambda", type=float, default=0.0)
    ap.add_argument("--delta-center-lambda", type=float, default=1.0)
    ap.add_argument("--inv-lambda", type=float, default=0.2)
    ap.add_argument("--temp-lambda", type=float, default=0.2)
    ap.add_argument("--temp-margin", type=float, default=0.05)
    ap.add_argument("--group-lambda", type=float, default=0.1)
    ap.add_argument("--grl-lambda", type=float, default=0.5)
    ap.add_argument("--no-lambda", type=float, default=0.5)
    ap.add_argument("--n-segments", type=int, default=0,
                    help="0=frame-level noisy-OR; >0=segment-level noisy-OR")
    ap.add_argument("--replace-video", action="store_true", default=False)
    ap.add_argument("--no-cf-lambda", type=float, default=0.5)
    ap.add_argument("--no-inv-lambda", type=float, default=0.2)
    ap.add_argument("--ablate", nargs="+", default=["no_noisy", "no_cf"])
    ap.add_argument("--out-name", default="cimil_no_results.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.device = args.device if torch.cuda.is_available() else "cpu"
    args.seed = args.seeds[0] if args.seeds else 0
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"settings": vars(args), "results": {}}
    for seed in args.seeds:
        args.seed = seed
        for ds in args.datasets:
            print(f"\n===== {ds} seed {seed} =====", flush=True)
            report["results"].setdefault(ds, {})
            report["results"][ds][str(seed)] = run_dataset(ds, args)
            with open(OUT / args.out_name, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
    print("Wrote", OUT / args.out_name, flush=True)


if __name__ == "__main__":
    main()
