"""Causal Noisy-OR Multiple Instance Learning for weakly supervised VAD.

The video label is modeled by a noisy-OR over frame-level anomaly
probabilities. Scene intervention is applied inside this likelihood: a
counterfactual scene code is swapped in, and both the frame probabilities and
the resulting video likelihood are required to be stable.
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


class CNMILModel(nn.Module):
    def __init__(self, d_model=128, conv_kernel=31, n_strata=8,
                 teacher_input=False):
        super().__init__()
        self.teacher_input = bool(teacher_input)
        pad = int(conv_kernel) // 2
        in_ch = 513 if self.teacher_input else 512
        self.temporal = nn.Sequential(
            nn.Conv1d(in_ch, d_model, int(conv_kernel), padding=pad),
            nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 1))
        self.scene_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, n_strata))

    def _score(self, z, tscore):
        h = self.temporal(z.transpose(1, 2)).transpose(1, 2)
        delta = self.head(h).squeeze(-1)
        if self.teacher_input and tscore is not None:
            t = tscore.clamp(1e-4, 1.0 - 1e-4)
            logits = torch.logit(t) + delta
        else:
            logits = delta
        return logits, delta, h

    def forward(self, x, mu, U, strata, lengths, grl_lambda=0.0,
                use_cf=True, use_grl=True, tscore=None):
        B, T, _ = x.shape
        c = (x.mean(dim=1) - mu) @ U
        z = x - c.unsqueeze(1) @ U[:, :c.shape[1]].T
        if self.teacher_input:
            z_in = torch.cat([z, tscore.unsqueeze(-1)], dim=-1)
        else:
            z_in = z
        pos = torch.arange(T, device=x.device)[None, :]
        mask = pos < lengths.to(x.device)[:, None]
        logits, delta, h = self._score(z_in, tscore)
        out = {"logits": logits, "delta": delta, "mask": mask, "z": z}
        if use_cf:
            c_cf = cimil.swap_scene_codes(c, strata)
            z_cf = z + c_cf.unsqueeze(1) @ U[:, :c_cf.shape[1]].T
            if self.teacher_input:
                z_cf_in = torch.cat([z_cf, tscore.unsqueeze(-1)], dim=-1)
            else:
                z_cf_in = z_cf
            logits_cf, delta_cf, _ = self._score(z_cf_in, tscore)
            out["logits_cf"] = logits_cf
            out["delta_cf"] = delta_cf
        if use_grl:
            rev = cimil.GradReverse.apply(h.mean(dim=1), grl_lambda)
            out["scene_logits"] = self.scene_head(rev)
        return out


def video_from_logits(logits, mask, y, agg="noisy", topk_ratio=0.1):
    if agg == "noisy":
        log_p0 = (F.logsigmoid(-logits) * mask).sum(dim=1) / mask.float().sum(
            dim=1).clamp(min=1)
        video = 1.0 - torch.exp(log_p0)
    else:
        p = torch.sigmoid(logits)
        vals = []
        for i in range(p.shape[0]):
            v = p[i][mask[i]]
            k = max(1, int(v.numel() * topk_ratio))
            vals.append(torch.topk(v, k).values.mean())
        video = torch.stack(vals)
    video = video.clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(video, y.float())
    return bce, video


def train_one(ds, seed, args, scene, cache, ablate="full"):
    cimil.set_seed(seed)
    X, y, lengths, teacher = cache
    loader = DataLoader(cimil.BagDataset(X, y, lengths, teacher),
                        batch_size=args.batch_size, shuffle=True)
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    strata_all = torch.as_tensor(scene["strata"], device=args.device,
                                 dtype=torch.long)
    use_cf = ablate != "no_cf"
    use_grl = ablate != "no_grl"
    use_group = ablate != "no_group"
    agg = "topk" if ablate == "topk" else "noisy"

    model = CNMILModel(d_model=args.d_model, conv_kernel=args.conv_kernel,
                       n_strata=args.k,
                       teacher_input=args.teacher_input).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    for ep in range(args.epochs):
        p = ep / max(1, args.epochs - 1)
        grl = args.grl_lambda * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
        total, n = 0.0, 0
        for xb, yb, lb, tb, bidx in loader:
            xb, yb, tb = xb.to(args.device), yb.to(args.device), tb.to(args.device)
            st = strata_all[bidx.to(args.device)]
            out = model(xb, mu, U, st, lb, grl_lambda=grl,
                        use_cf=use_cf, use_grl=use_grl, tscore=tb)
            bce, video = video_from_logits(out["logits"], out["mask"], yb,
                                           agg=agg)
            loss = bce

            if use_cf:
                bce_cf, video_cf = video_from_logits(
                    out["logits_cf"], out["mask"], yb, agg=agg)
                loss = loss + args.cf_lambda * bce_cf
                p1 = torch.sigmoid(out["logits"]).detach()
                p2 = torch.sigmoid(out["logits_cf"])
                m = out["mask"]
                loss = loss + args.cons_lambda * (
                    ((p2 - p1).pow(2) * m).sum() /
                    m.float().sum().clamp(min=1))

            if use_grl:
                loss = loss + F.cross_entropy(out["scene_logits"], st)

            if use_group:
                per_video = F.binary_cross_entropy(
                    video, yb.float(), reduction="none")
                risks = []
                for g in torch.unique(st):
                    m = st == g
                    if int(m.sum()) > 1:
                        risks.append(per_video[m].mean())
                if risks:
                    loss = loss + args.group_lambda * torch.stack(risks).max()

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
def predict_scores(model, X, lengths, args, scene, teacher=None):
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    if teacher is None:
        teacher = np.zeros((len(X), X.shape[1]), dtype=np.float32)
    loader = DataLoader(cimil.BagDataset(X, np.zeros(len(X)), lengths, teacher),
                        batch_size=args.batch_size, shuffle=False)
    out = []
    for xb, _, lb, tb, _ in loader:
        xb, tb = xb.to(args.device), tb.to(args.device)
        st = torch.zeros(len(xb), dtype=torch.long, device=args.device)
        res = model(xb, mu, U, st, lb, use_cf=False, use_grl=False,
                    tscore=tb)
        p = torch.sigmoid(res["logits"])
        for i, L in enumerate(lb.tolist()):
            out.append(p[i, : int(L)].cpu().numpy())
    return out


@torch.no_grad()
def predict_deltas(model, X, lengths, args, scene, teacher=None):
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    if teacher is None:
        teacher = np.zeros((len(X), X.shape[1]), dtype=np.float32)
    loader = DataLoader(cimil.BagDataset(X, np.zeros(len(X)), lengths, teacher),
                        batch_size=args.batch_size, shuffle=False)
    outs = []
    for xb, _, lb, tb, _ in loader:
        xb, tb = xb.to(args.device), tb.to(args.device)
        st = torch.zeros(len(xb), dtype=torch.long, device=args.device)
        res = model(xb, mu, U, st, lb, use_cf=False, use_grl=False,
                    tscore=tb)
        for i, L in enumerate(lb.tolist()):
            outs.append(res["delta"][i, : int(L)].cpu().numpy())
    return outs


def run_dataset(ds, args):
    t0 = time.time()
    Xtr, ytr, ltr, strtr = cimil.build_cache(ds, "train", args.T)
    Xte, yte, lte, strte = cimil.build_cache(ds, "test", args.T)
    if args.teacher_input:
        tag = args.teacher_tag or ("cbs15" if ds == "ucf" else "cbsms")
        ttr, tstems = cimil.build_teacher_scores(
            ds, "train", args.T, args.device, max_videos=args.n_train,
            tag=f"{tag}_N{args.n_train}")
        tte, teststems = cimil.build_teacher_scores(
            ds, "test", args.T, args.device, tag=tag)
        tr_map = {str(s): i for i, s in enumerate(strtr)}
        te_map = {str(s): i for i, s in enumerate(strte)}
        sel = np.asarray([tr_map[str(s)] for s in tstems], dtype=np.int64)
        selte = np.asarray([te_map[str(s)] for s in teststems], dtype=np.int64)
        ts = cimil.smooth_valid(ttr, ltr[sel], args.teacher_smooth)
        ts_te = cimil.smooth_valid(tte, lte[selte], args.teacher_smooth)
        Xs, ys, ls = Xtr[sel], ytr[sel], ltr[sel]
        Xte, lte = Xte[selte], lte[selte]
    else:
        rng = np.random.default_rng(args.seed)
        pos = np.where(ytr == 1)[0]
        neg = np.where(ytr == 0)[0]
        n_each = min(args.n_train // 2, len(pos), len(neg))
        sel = np.sort(np.concatenate([
            rng.choice(pos, size=n_each, replace=False),
            rng.choice(neg, size=n_each, replace=False)]))
        Xs, ys, ls, ts = Xtr[sel], ytr[sel], ltr[sel], None
        ts_te = None
    scene = cimil.fit_scene_basis(Xs, ys, k=args.k, d=args.d, seed=args.seed)

    fq_s = fl_s = None
    if args.eval_full and args.teacher_input:
        tag = args.teacher_tag or ("cbs15" if ds == "ucf" else "cbsms")
        full_tag = f"{tag}_full"
        kw = dict(w1=0.0, w2=1.5)
        if tag == "cbsms":
            kw.update(dist_tau=2.0, dist_alpha=0.5)
        fq_all, fl_all, fst_all = cimil.build_full_teacher_scores(
            ds, "test", args.device, tag=full_tag, **kw)
        fst_map = {str(s): i for i, s in enumerate(fst_all)}
        selected_stems = strte[selte] if args.teacher_input else strte
        fsel = [fst_map[str(s)] for s in selected_stems]
        fq_s = [np.convolve(np.asarray(fq_all[int(i)], dtype=np.float32)[
                : int(fl_all[int(i)])], np.ones(args.full_smooth) /
                args.full_smooth, mode="same") for i in fsel]
        fl_s = fl_all[fsel]

    def evaluate(model):
        scores = predict_scores(model, Xte, lte, args, scene, teacher=ts_te)
        metrics = cimil.frame_metric(ds, scores, args)
        out = {"metrics": metrics}
        if fq_s is not None:
            deltas = predict_deltas(model, Xte, lte, args, scene,
                                     teacher=ts_te)
            full = cimil.full_resolution_scores(fq_s, fl_s, lte, deltas,
                                                args.full_smooth)
            out["full_metrics"] = cimil.frame_metric(ds, full, args)
        return out

    result = {"scene_probe": cimil.scene_probe(scene, Xs, ys, args.T),
              "seeds": {}, "ablations": {}}
    model = train_one(ds, args.seed, args, scene, (Xs, ys, ls, ts), "full")
    result["seeds"][str(args.seed)] = evaluate(model)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for ab in args.ablate:
        if ab == "full":
            continue
        model = train_one(ds, args.seed, args, scene, (Xs, ys, ls, ts), ab)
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
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--conv-kernel", type=int, default=31)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--teacher-input", action="store_true")
    ap.add_argument("--teacher-tag", default=None)
    ap.add_argument("--teacher-smooth", type=int, default=5)
    ap.add_argument("--eval-full", action="store_true")
    ap.add_argument("--full-smooth", type=int, default=5)
    ap.add_argument("--cf-lambda", type=float, default=1.0)
    ap.add_argument("--cons-lambda", type=float, default=0.2)
    ap.add_argument("--group-lambda", type=float, default=0.1)
    ap.add_argument("--grl-lambda", type=float, default=0.5)
    ap.add_argument("--ablate", nargs="+",
                    default=["no_cf", "no_grl", "no_group", "topk"])
    ap.add_argument("--out-name", default="cn_mil_results.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.device = args.device if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    report = {"settings": vars(args), "results": {}}
    for seed in args.seeds:
        args.seed = seed
        for ds in args.datasets:
            print(f"\n===== {ds} seed {seed} =====", flush=True)
            report["results"].setdefault(ds, {})
            res = run_dataset(ds, args)
            report["results"][ds][str(seed)] = res
            with open(OUT / args.out_name, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
    print("Wrote", OUT / args.out_name, flush=True)


if __name__ == "__main__":
    main()
