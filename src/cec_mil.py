"""Causal Event-Complete MIL prototype.

The learnable unit is a small set of Gaussian event kernels instead of a
frame-wise residual. Event parameters are learned on scene-residualized CLIP
features under scene-code and Fourier interventions, and can be applied to
full-resolution teacher scores directly because they live in normalized time.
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


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def fourier_perturb(z, strength=0.2):
    """Perturb Fourier amplitude along the temporal axis, preserving phase."""
    spec = torch.fft.rfft(z, dim=1)
    amp = spec.abs()
    phase = torch.atan2(spec.imag, spec.real)
    Fbin = amp.shape[2]
    noise = torch.rand(1, 1, Fbin, device=z.device)
    scale = 1.0 + strength * (2.0 * noise - 1.0)
    scale[:, :, 0] = 1.0
    amp = amp * scale
    real = amp * torch.cos(phase)
    imag = amp * torch.sin(phase)
    return torch.fft.irfft(torch.complex(real, imag), n=z.shape[1], dim=1)


class EventMILModel(nn.Module):
    def __init__(self, d_in=512, d_model=128, n_slots=8, n_strata=8,
                 conv_kernel=31, topk=1024):
        super().__init__()
        self.n_slots = int(n_slots)
        self.topk = int(topk)
        self.shared = nn.Sequential(nn.Linear(512, d_model), nn.GELU())
        k = int(conv_kernel)
        self.temp_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, k, padding=k // 2, groups=d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, 1))
        self.slot = nn.Parameter(torch.randn(self.n_slots, d_model) * 0.02)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.param_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 3))
        nn.init.normal_(self.param_head[-1].weight, std=0.01)
        nn.init.zeros_(self.param_head[-1].bias)
        self.event_scale = nn.Parameter(torch.tensor(0.0))
        self.scene_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, n_strata))

    def _event_params(self, z_feat, tscore, lengths):
        B, T, _ = z_feat.shape
        h = self.shared(z_feat)
        h = self.temp_conv(h.transpose(1, 2)).transpose(1, 2)
        q = self.q_proj(self.slot)[None].expand(B, -1, -1)
        k = self.k_proj(h)
        v = self.v_proj(h)
        attn = torch.softmax(torch.matmul(q, k.transpose(1, 2)) /
                             np.sqrt(h.shape[-1]), dim=-1)
        ctx = torch.matmul(attn, v)
        raw = self.param_head(ctx)
        mu = torch.sigmoid(raw[..., 0])
        sigma = F.softplus(raw[..., 1]) * 0.05 + 0.01
        alpha = torch.softmax(raw[..., 2], dim=1)
        pos = torch.arange(T, device=z_feat.device, dtype=torch.float32)[None, :]
        pos = pos / lengths.to(z_feat.device).float()[:, None].clamp(min=1)
        dist = (pos[:, None, :] - mu[:, :, None]) / sigma[:, :, None].clamp(min=1e-3)
        kernel = torch.exp(-0.5 * dist.pow(2))
        smap = (alpha[:, :, None] * kernel).sum(dim=1)
        t = tscore.squeeze(-1).clamp(1e-4, 1 - 1e-4)
        logits = torch.logit(t) + self.event_scale * smap
        return {"logits": logits, "mu": mu, "sigma": sigma,
                "alpha": alpha, "smap": smap, "h": h, "attn": attn}

    def _bag_score(self, logits, lengths):
        B, T = logits.shape
        device = logits.device
        pos = torch.arange(T, device=device)[None, :]
        mask = pos < lengths.to(device)[:, None]
        out = []
        for i in range(B):
            v = logits[i][mask[i]]
            k = min(self.topk, int(v.numel()))
            out.append(torch.topk(v, k)[0].mean())
        return torch.stack(out)

    def forward(self, content, raw_mean, strata, mu, U, args, training=True,
                lengths=None):
        feat, tscore = content[..., :-1], content[..., -1:]
        c = (feat - mu) @ U
        z = feat - c @ U.T
        B, T, _ = z.shape
        device = z.device
        pos = torch.arange(T, device=device)[None, :]
        pad = (pos >= lengths.to(device)[:, None]) if lengths is not None else None

        out_f = self._event_params(z, tscore, lengths)
        if pad is not None:
            out_f["logits"] = out_f["logits"].masked_fill(pad, -1e4)
        out_f["score"] = self._bag_score(out_f["logits"], lengths)
        out = {"factual": out_f, "c": c, "z": z, "padding_mask": pad}

        if args.use_cf:
            with torch.no_grad():
                c_cf = cimil.swap_scene_codes(c.detach(), strata)
            z_cf = z + c_cf @ U.T
            out_cf = self._event_params(z_cf, tscore, lengths)
            if pad is not None:
                out_cf["logits"] = out_cf["logits"].masked_fill(pad, -1e4)
            out_cf["score"] = self._bag_score(out_cf["logits"], lengths)
            out["cf"] = out_cf

        if args.use_fourier:
            z_fo = fourier_perturb(z, strength=args.fourier_strength)
            out_fo = self._event_params(z_fo, tscore, lengths)
            if pad is not None:
                out_fo["logits"] = out_fo["logits"].masked_fill(pad, -1e4)
            out_fo["score"] = self._bag_score(out_fo["logits"], lengths)
            out["fourier"] = out_fo

        if args.use_grl:
            rev = GradReverse.apply(out_f["h"].mean(dim=1), args.grl_lambda)
            out["scene_logits"] = self.scene_head(rev)
        return out


def event_loss(outputs, y, strata, args, teacher, lengths):
    device = y.device
    yf = y.float()
    target = teacher.clamp(0.01, 0.99)
    T = outputs["factual"]["logits"].shape[1]
    pos = torch.arange(T, device=device)[None, :]
    mask = pos < lengths.to(device)[:, None]
    n_valid = mask.float().sum().clamp(min=1.0)

    f = outputs["factual"]
    frame_map = F.binary_cross_entropy_with_logits(f["logits"], target,
                                                    reduction="none")
    frame = (frame_map * mask).sum() / n_valid
    video = F.binary_cross_entropy_with_logits(f["score"], yf)
    loss = frame + args.video_lambda * video
    per_video = (frame_map * mask).sum(dim=1) / lengths.to(device).float().clamp(min=1)

    cf_loss = torch.zeros((), device=device)
    cf_event = torch.zeros((), device=device)
    if "cf" in outputs:
        cf = outputs["cf"]
        cf_map = F.binary_cross_entropy_with_logits(cf["logits"], target,
                                                    reduction="none")
        cf_loss = (cf_map * mask).sum() / n_valid
        cf_event = (
            (f["mu"] - cf["mu"]).pow(2).mean() +
            (f["sigma"] - cf["sigma"]).pow(2).mean() +
            (f["alpha"] - cf["alpha"]).pow(2).mean() +
            ((f["smap"] - cf["smap"]).pow(2) * mask).sum() / n_valid
        )
        loss = loss + args.cf_lambda * cf_loss + args.event_lambda * cf_event
        per_video = per_video + (cf_map * mask).sum(dim=1) / lengths.to(device).float().clamp(min=1)

    fo_event = torch.zeros((), device=device)
    if "fourier" in outputs:
        fo = outputs["fourier"]
        fo_map = F.binary_cross_entropy_with_logits(fo["logits"], target,
                                                    reduction="none")
        fo_loss = (fo_map * mask).sum() / n_valid
        fo_event = (
            (f["mu"] - fo["mu"]).pow(2).mean() +
            (f["sigma"] - fo["sigma"]).pow(2).mean() +
            (f["alpha"] - fo["alpha"]).pow(2).mean() +
            ((f["smap"] - fo["smap"]).pow(2) * mask).sum() / n_valid
        )
        loss = loss + args.cf_lambda * fo_loss + args.fourier_lambda * fo_event

    group = torch.zeros((), device=device)
    if args.use_group:
        vals = []
        for k in torch.unique(strata):
            m = strata == k
            if int(m.sum()) > 1:
                vals.append(per_video[m].mean())
        group = torch.stack(vals).var() if len(vals) > 1 else group
        loss = loss + args.group_lambda * group

    scene = torch.zeros((), device=device)
    if args.use_grl:
        scene = F.cross_entropy(outputs["scene_logits"], strata)
        loss = loss + scene

    return loss, {"frame": float(frame.detach()), "video": float(video.detach()),
                  "cf": float(cf_loss.detach()), "cf_event": float(cf_event.detach()),
                  "fo_event": float(fo_event.detach()),
                  "group": float(group.detach()), "scene": float(scene.detach())}


def train_one(ds, seed, args, scene, cache, ablate="full"):
    cimil.set_seed(seed)
    X, y, lengths, teacher = cache
    loader = DataLoader(cimil.BagDataset(X, y, lengths, teacher),
                        batch_size=args.batch_size, shuffle=True)
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    local = argparse.Namespace(**vars(args))
    if ablate == "no_cf":
        local.use_cf = False
    elif ablate == "no_fourier":
        local.use_fourier = False
    elif ablate == "no_group":
        local.use_group = False
    elif ablate == "no_grl":
        local.use_grl = False

    model = EventMILModel(d_model=args.d_model, n_slots=args.slots,
                          n_strata=args.k, conv_kernel=args.conv_kernel,
                          topk=args.topk).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    strata_all = torch.as_tensor(scene["strata"], device=args.device)
    model.train()
    for ep in range(args.epochs):
        p = ep / max(1, args.epochs - 1)
        local.grl_lambda = args.grl_lambda * (
            2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
        total, n = 0.0, 0
        for xb, yb, lb, tb, bidx in loader:
            xb, yb, tb = xb.to(args.device), yb.to(args.device), tb.to(args.device)
            st = strata_all[bidx.to(args.device)]
            xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1)
            out = model(xin, xb.mean(dim=1), st, mu, U, local, lengths=lb)
            loss, _ = event_loss(out, yb, st, local, tb, lb)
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
def predict_event_params(model, X, lengths, args, scene, teacher):
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    ds = cimil.BagDataset(X, np.zeros(len(X)), lengths, teacher)
    loader = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False)
    out = []
    for xb, _, lb, tb, _ in loader:
        xb, tb = xb.to(args.device), tb.to(args.device)
        xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1)
        flags = argparse.Namespace(use_cf=False, use_fourier=False,
                                   use_group=False, use_grl=False)
        res = model(xin, xb.mean(dim=1),
                    torch.zeros(len(xb), device=args.device, dtype=torch.long),
                    mu, U, flags, lengths=lb)
        f = res["factual"]
        for i in range(len(xb)):
            out.append({
                "mu": f["mu"][i].cpu().numpy(),
                "sigma": f["sigma"][i].cpu().numpy(),
                "alpha": f["alpha"][i].cpu().numpy(),
                "scale": float(model.event_scale.detach().cpu()),
            })
    return out


@torch.no_grad()
def build_event_scores(params, full_scores, full_lengths, smooth=5):
    out = []
    for pr, q, L in zip(params, full_scores, full_lengths):
        q = np.asarray(q, dtype=np.float32)[: int(L)]
        pos = np.arange(int(L), dtype=np.float32) / max(1, int(L) - 1)
        dist = (pos[None, :] - pr["mu"][:, None]) / np.clip(pr["sigma"][:, None], 1e-3, None)
        smap = (pr["alpha"][:, None] * np.exp(-0.5 * dist ** 2)).sum(axis=0)
        z = np.clip(q, 1e-4, 1 - 1e-4)
        logits = np.log(z / (1 - z)) + pr["scale"] * smap
        s = 1.0 / (1.0 + np.exp(-logits))
        if smooth and int(smooth) > 1:
            k = np.ones(int(smooth), dtype=np.float32) / int(smooth)
            s = np.convolve(s, k, mode="same")
        out.append(s.astype(np.float32))
    return out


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
        params = predict_event_params(model, Xte, lte, args, scene, tte)
        full = build_event_scores(params, fq_s, fl_s, args.full_smooth)
        return {"full_metrics": cimil.frame_metric(ds, full, args),
                "event_scale": round(float(model.event_scale.detach().cpu()), 4)}

    result = {"seeds": {}, "ablations": {}}
    model = train_one(ds, args.seed, args, scene, (Xs, ys, ls, ttr), "full")
    result["seeds"][str(args.seed)] = evaluate(model)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for ab in args.ablate:
        if ab == "full":
            continue
        model = train_one(ds, args.seed, args, scene, (Xs, ys, ls, ttr), ab)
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
    ap.add_argument("--slots", type=int, default=8)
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
    ap.add_argument("--cf-lambda", type=float, default=0.1)
    ap.add_argument("--event-lambda", type=float, default=0.2)
    ap.add_argument("--fourier-lambda", type=float, default=0.2)
    ap.add_argument("--fourier-strength", type=float, default=0.2)
    ap.add_argument("--group-lambda", type=float, default=0.1)
    ap.add_argument("--grl-lambda", type=float, default=0.5)
    ap.add_argument("--use-cf", action="store_true", default=True)
    ap.add_argument("--use-fourier", action="store_true", default=True)
    ap.add_argument("--use-group", action="store_true", default=True)
    ap.add_argument("--use-grl", action="store_true", default=True)
    ap.add_argument("--ablate", nargs="+", default=["no_cf", "no_fourier"])
    ap.add_argument("--out-name", default="cec_mil_results.json")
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
