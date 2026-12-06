"""BG-HV-CEI: background-residual, hierarchically verified CEI-MIL.

This is a trainable methodological extension of CEI-MIL:
  1. a normal-background neural field predicts the expected feature at time t
     from temporal context and scene codes while the center input is masked;
  2. the background residual defines/refines pseudo-event anchors, replacing
     exclusive reliance on the frozen teacher's high-score runs;
  3. a hierarchical verification gate scores each candidate event by residual
     strength, temporal coherence and motion stability before it modulates the
     residual logit.

The event branch remains additive on CIMIL v5. With event_scale = 0 the model
reduces exactly to CIMIL v5, preserving the strict generalization property.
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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import cimil
import cei_mil
import supplemental_experiments as sup

OUT = cimil.OUT


class BackgroundField(nn.Module):
    """Masked-center temporal field that predicts normal background features."""

    def __init__(self, d_in=512, d_scene=8, kernel=31):
        super().__init__()
        k = int(kernel)
        assert k % 2 == 1 and k >= 3
        self.kernel = k
        cin = d_in + d_scene + 2
        self.temporal = nn.Conv1d(cin, cin, k, padding=k // 2, groups=cin)
        self.proj = nn.Conv1d(cin, d_in, 1)
        with torch.no_grad():
            self.temporal.weight[:, :, k // 2].zero_()
            nn.init.normal_(self.proj.weight, std=0.01)
            nn.init.zeros_(self.proj.bias)

    def forward(self, z, c, lengths):
        B, T, _ = z.shape
        device = z.device
        if c.dim() == 2:
            c = c[:, None, :].expand(B, T, -1)
        pos = torch.arange(T, device=device, dtype=torch.float32)[None, :]
        pos = pos / lengths.to(device).float()[:, None].clamp(min=1)
        enc = torch.stack([torch.sin(2 * np.pi * pos),
                           torch.cos(2 * np.pi * pos)], dim=-1)
        x = torch.cat([z, c, enc], dim=-1)
        h = self.temporal(x.transpose(1, 2)).transpose(1, 2)
        pred = self.proj(h.transpose(1, 2)).transpose(1, 2)
        return pred


class BGHVEventAnchor(cei_mil.EventAnchor):
    """Event anchor with background residual and temporal verification."""

    def __init__(self, d_model=128, n_events=4, kernel=31, use_verify=True,
                 bounded=False):
        super().__init__(d_model=d_model, n_events=n_events, kernel=kernel)
        self.use_verify = bool(use_verify)
        self.bounded = bool(bounded)
        self.verify = nn.Linear(5, 1)
        nn.init.zeros_(self.verify.weight)
        nn.init.zeros_(self.verify.bias)

    def forward(self, r, a_mu, a_sig, lengths):
        B, T, _ = r.shape
        device = r.device
        h = self.shared(r)
        h = self.tconv(h.transpose(1, 2)).transpose(1, 2)
        q = self.q_proj(self.slot)[None].expand(B, -1, -1)
        kk = self.k_proj(h)
        vv = self.v_proj(h)
        attn = torch.softmax(torch.matmul(q, kk.transpose(1, 2)) /
                             np.sqrt(h.shape[-1]), dim=-1)
        ctx = torch.matmul(attn, vv)
        raw = self.head(ctx)
        mu = a_mu + 0.05 * torch.tanh(raw[..., 0])
        sig = a_sig * torch.exp(0.2 * torch.tanh(raw[..., 1]))
        alpha = torch.sigmoid(raw[..., 2])
        pos = torch.arange(T, device=device, dtype=torch.float32)[None, :]
        pos = pos / lengths.to(device).float()[:, None].clamp(min=1)
        dist = (pos[:, None, :] - mu[:, :, None]) / \
            sig[:, :, None].clamp(min=1e-3)
        kernel = torch.exp(-0.5 * dist.pow(2))
        valid = pos < 1.0
        kernel = kernel * valid[:, None, :]

        # Hierarchical verification: coherent residual, low dispersion and
        # low frame-to-frame instability indicate a real temporal event.
        rmag = (r * r).mean(dim=-1)  # [B,T]
        diff = torch.abs(rmag[:, 1:] - rmag[:, :-1])
        diff = torch.cat([diff[:, :1], diff], dim=1)
        wsum = kernel.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w = kernel / wsum
        mean = (w * rmag[:, None, :]).sum(dim=-1)
        var = torch.sqrt((w * (rmag[:, None, :] - mean[:, :, None]).pow(2))
                         .sum(dim=-1).clamp(min=1e-8))
        grad = (w * diff[:, None, :]).sum(dim=-1)
        vfeat = torch.stack([mean, var, grad, alpha, alpha * (1 - alpha)],
                            dim=-1)
        vlogit = self.verify(vfeat).squeeze(-1)
        v = torch.sigmoid(vlogit)
        if not self.use_verify:
            gate = torch.ones_like(v)
        elif self.bounded:
            gate = 0.5 + 0.5 * torch.tanh(vlogit)
        else:
            gate = 2.0 * v
        alpha_eff = alpha * gate

        smap = (alpha_eff[:, :, None] * kernel).sum(dim=1)
        centered = smap - (smap * valid).sum(dim=1, keepdim=True) / \
            valid.float().sum(dim=1, keepdim=True).clamp(min=1)
        return {"delta": centered, "smap": smap, "mu": mu, "sig": sig,
                "alpha": alpha_eff, "alpha_raw": alpha, "verify": gate,
                "verify_mean": mean, "verify_var": var, "verify_grad": grad}


class BGHVModel(nn.Module):
    """CIMIL v5 base + background-residual verified event branch."""

    def __init__(self, base, event, bg, bg_scale=1.0, bg_mix=1.0):
        super().__init__()
        self.base = base
        self.event = event
        self.bg = bg
        self.bg_scale = float(bg_scale)
        self.bg_mix = float(bg_mix)
        self.event_scale = nn.Parameter(torch.tensor(0.3))

    def _residual(self, z, c, lengths):
        pred = self.bg(z, c, lengths)
        r = (z - pred) * self.bg_scale
        pos = torch.arange(z.shape[1], device=z.device)[None, :]
        r = r * (pos < lengths.to(z.device)[:, None]).unsqueeze(-1)
        return r

    def forward(self, content, raw_mean, strata, mu, U, a_mu, a_sig, args,
                lengths=None):
        out = self.base(content, raw_mean, strata, mu, U, args, lengths=lengths)
        z = out["z_feat"]
        c = out["c"]
        r = self._residual(z, c, lengths)
        ev_in = z + self.bg_mix * r
        ef = self.event(ev_in, a_mu, a_sig, lengths)
        scale = self.event_scale
        out["logits"] = out["logits"] + scale * ef["delta"]
        valid = ~out["padding_mask"] if out.get("padding_mask") is not None else None
        out["score"] = self.base.bag_score(out["logits"], valid)
        out["event_f"] = ef
        out["bg_residual"] = r
        if "logits_cf" in out:
            z_cf = z + out["c_cf"] @ U.T
            r_cf = self._residual(z_cf, out["c_cf"], lengths)
            ec = self.event(z_cf + self.bg_mix * r_cf, a_mu, a_sig, lengths)
            out["logits_cf"] = out["logits_cf"] + scale * ec["delta"]
            out["score_cf"] = self.base.bag_score(out["logits_cf"], valid)
            out["event_cf"] = ec
        return out


def pretrain_background(ds, seed, args, scene, cache):
    """Fit the normal background field on normal training videos only."""
    Xtr, ytr, ltr, _ = cache
    Xs = np.asarray(Xtr, dtype=np.float32)
    means = Xs.mean(axis=1)
    c = (means - scene["mu"]) @ scene["U"]
    z = Xs - c[:, None, :] @ scene["U"].T
    normal = np.where(np.asarray(ytr) == 0)[0]
    cimil.set_seed(seed + 1000)
    bg = BackgroundField(d_in=Xs.shape[-1], d_scene=scene["U"].shape[1],
                         kernel=args.bg_kernel).to(args.device)
    ds_bg = TensorDataset(torch.from_numpy(z[normal]),
                          torch.from_numpy(c[normal]),
                          torch.from_numpy(ltr[normal].astype(np.int64)))
    loader = DataLoader(ds_bg, batch_size=args.bg_batch, shuffle=True)
    opt = torch.optim.AdamW(bg.parameters(), lr=args.bg_lr, weight_decay=1e-5)
    for ep in range(args.bg_epochs):
        bg.train()
        total, n = 0.0, 0
        for zb, cb, lb in loader:
            zb, cb, lb = zb.to(args.device), cb.to(args.device), lb.to(args.device)
            pred = bg(zb, cb, lb)
            pos = torch.arange(zb.shape[1], device=zb.device)[None, :]
            mask = (pos < lb[:, None]).unsqueeze(-1).float()
            loss = ((pred - zb).pow(2) * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(bg.parameters(), 5.0)
            opt.step()
            total += float(loss.detach()) * len(zb)
            n += len(zb)
        print(f"  [{ds} bg] ep {ep+1}/{args.bg_epochs} mse {total/n:.5f}",
              flush=True)
    for p in bg.parameters():
        p.requires_grad_(False)
    bg.eval()
    with torch.no_grad():
        r = []
        for i in range(0, len(normal), args.bg_batch * 2):
            idx = normal[i:i + args.bg_batch * 2]
            zb = torch.from_numpy(z[idx]).to(args.device)
            cb = torch.from_numpy(c[idx]).to(args.device)
            lb = torch.from_numpy(ltr[idx].astype(np.int64)).to(args.device)
            pred = bg(zb, cb, lb)
            pos = torch.arange(zb.shape[1], device=zb.device)[None, :]
            mask = (pos < lb[:, None]).unsqueeze(-1).float()
            rr = (zb - pred) * mask
            r.append(rr.cpu().numpy().astype(np.float32))
    r = np.concatenate(r, axis=0)
    scale = 1.0 / max(float(np.sqrt((r * r).mean())), 1e-4)
    return bg, scale, z, c


@torch.no_grad()
def residual_arrays(bg, z, c, lengths, scale, device, batch=8):
    """Return per-video background residuals as float32 arrays."""
    bg.eval()
    z = np.asarray(z, dtype=np.float32)
    c = np.asarray(c, dtype=np.float32)
    out = []
    for i in range(0, len(z), batch):
        zb = torch.from_numpy(z[i:i + batch]).to(device)
        cb = torch.from_numpy(c[i:i + batch]).to(device)
        lb = torch.from_numpy(np.asarray(lengths[i:i + batch], dtype=np.int64)).to(device)
        pred = bg(zb, cb, lb)
        pos = torch.arange(zb.shape[1], device=device)[None, :]
        mask = (pos < lb[:, None]).unsqueeze(-1).float()
        rr = (zb - pred) * scale * mask
        arr = rr.cpu().numpy().astype(np.float32)
        T = arr.shape[1]
        for j in range(arr.shape[0]):
            L = min(int(lengths[i + j]), T)
            out.append(arr[j, :L].copy())
        del rr, arr, pred
    return out


def refine_anchors(anchor, residuals, lengths, blend=0.5):
    """Blend teacher intensity targets with normal-background residual response."""
    a_mu, a_sig, a_tgt, a_valid = anchor
    new_tgt = a_tgt.copy()
    for i, r in enumerate(residuals):
        if not a_valid[i].any():
            continue
        L = min(int(lengths[i]), len(r))
        rmag = (r[:L] ** 2).mean(axis=-1)
        pos = np.arange(L, dtype=np.float32) / max(1, L - 1)
        w = np.exp(-0.5 * ((pos[None, :] - a_mu[i, :, None]) /
                           np.clip(a_sig[i, :, None], 1e-3, None)) ** 2)
        w = w * (pos[None, :] < 1.0)
        ws = w.sum(axis=-1, keepdims=True).clip(min=1e-6)
        in_mean = (w * rmag[None, :]).sum(axis=-1) / ws[:, 0]
        base = float(rmag.mean())
        sd = max(float(rmag.std()), 1e-6)
        r_score = 1.0 / (1.0 + np.exp(-np.clip((in_mean - base) / sd, -10, 10)))
        idx = a_valid[i].astype(bool)
        new_tgt[i, idx] = (1 - blend) * a_tgt[i, idx] + blend * r_score[idx]
    return a_mu, a_sig, new_tgt, a_valid


def train_one(ds, seed, args, scene, bg, bg_scale, cache, anchor, ablate="full"):
    cimil.set_seed(seed)
    X, y, lengths, teacher = cache
    a_mu, a_sig, a_tgt, a_valid = anchor
    loader = DataLoader(cimil.BagDataset(X, y, lengths, teacher),
                        batch_size=args.batch_size, shuffle=True)
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    amu_t = torch.as_tensor(a_mu, device=args.device, dtype=torch.float32)
    asig_t = torch.as_tensor(a_sig, device=args.device, dtype=torch.float32)
    atgt_t = torch.as_tensor(a_tgt, device=args.device, dtype=torch.float32)
    aval_t = torch.as_tensor(a_valid, device=args.device, dtype=torch.float32)

    local = argparse.Namespace(**vars(args))
    for k, v in dict(use_residual=True, use_cf=True, use_grl=True,
                     use_group=True, use_temp=True, teacher_input=True,
                     residual_calib=True, residual_gate=False,
                     bag_offset=False, multi_scale=False).items():
        setattr(local, k, v)
    if ablate == "no_cf":
        local.use_cf = False
    elif ablate == "no_event":
        local.alpha_lambda = 0.0
        local.event_lambda = 0.0

    base = cimil.CIMILModel(
        d_in=513, T=args.T, n_strata=args.k, topk=args.topk,
        arch="conv", teacher_input=True, residual_calib=True,
        conv_kernel=args.conv_kernel).to(args.device)
    rng = torch.get_rng_state()
    np_rng = np.random.get_state()
    use_verify = ablate not in ("no_hv", "refine_only")
    bg_mix = args.bg_mix
    if ablate == "refine_only":
        bg_mix = 0.0
    if ablate == "gate_only":
        bg_mix = 0.0
    event = BGHVEventAnchor(d_model=args.d_model, n_events=args.n_events,
                            kernel=args.conv_kernel,
                            use_verify=use_verify,
                            bounded=getattr(args, "bounded_gate", False)).to(args.device)
    torch.set_rng_state(rng)
    np.random.set_state(np_rng)
    model = BGHVModel(base, event, bg, bg_scale, bg_mix).to(args.device)
    if ablate == "no_event":
        model.event_scale.data.fill_(0.0)
        model.event_scale.requires_grad_(False)
        for p in model.event.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)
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
            idx = bidx.to(args.device)
            st = strata_all[idx]
            raw_mean = xb.mean(dim=1)
            xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1)
            out = model(xin, raw_mean, st, mu, U, amu_t[idx], asig_t[idx],
                        local, lengths=lb)
            loss, _ = cimil.causal_loss(out, yb, st, local, tb, lb)
            if ablate != "no_event":
                ef = out["event_f"]
                tgt, av = atgt_t[idx], aval_t[idx]
                alpha_loss = ((ef["alpha"] - tgt).pow(2) * av).sum() / \
                    av.sum().clamp(min=1.0)
                loss = loss + args.alpha_lambda * alpha_loss
                if "event_cf" in out:
                    ec = out["event_cf"]
                    evt_inv = (
                        (ef["mu"] - ec["mu"]).pow(2).mean() +
                        (ef["sig"] - ec["sig"]).pow(2).mean() +
                        (ef["alpha"] - ec["alpha"]).pow(2).mean() +
                        (ef["delta"] - ec["delta"]).pow(2).mean())
                    loss = loss + args.event_lambda * evt_inv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters()
                                      if p.requires_grad], 5.0)
            opt.step()
            total += float(loss.detach()) * len(yb)
            n += len(yb)
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  [{ds} {ablate} seed{seed}] ep {ep+1}/{args.epochs} "
                  f"loss {total/n:.4f} escale "
                  f"{float(model.event_scale.detach()):.3f}", flush=True)
    return model


@torch.no_grad()
def get_deltas(model, X, lengths, args, scene, anchor, teacher):
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    amu_t = torch.as_tensor(anchor[0], device=args.device, dtype=torch.float32)
    asig_t = torch.as_tensor(anchor[1], device=args.device, dtype=torch.float32)
    ds = cimil.BagDataset(X, np.zeros(len(X)), lengths, teacher)
    loader = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False)
    flags = argparse.Namespace(use_residual=True, use_cf=False, use_grl=False,
                               use_group=False, use_temp=False,
                               teacher_input=True)
    deltas, scales = [], []
    for xb, _, lb, tb, bidx in loader:
        xb, tb = xb.to(args.device), tb.to(args.device)
        idx = bidx.to(args.device)
        xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1)
        out = model(xin, xb.mean(dim=1),
                    torch.zeros(len(xb), dtype=torch.long, device=args.device),
                    mu, U, amu_t[idx], asig_t[idx], flags, lengths=lb)
        total = out["logits"] - torch.logit(
            tb.squeeze(-1).clamp(1e-4, 1 - 1e-4))
        for i in range(len(xb)):
            L = int(lb[i])
            deltas.append(total[i, :L].cpu().numpy().astype(np.float32))
        scales.append(float(model.event_scale.detach().cpu()))
    return deltas, scales[0] if scales else 0.0


def build_selected_train(ds, T, wanted):
    """Build only the teacher-selected training videos, avoiding a 16 GB load."""
    cfg = cimil.CFG[ds]
    df = pd.read_csv(cimil.ROOT / "list" / cfg["train_csv"])
    wanted = set(str(s) for s in wanted)
    Xs, ys, lens, stems = [], [], [], []
    for stem, g in df.groupby(df["path"].map(cimil.video_stem), sort=True):
        if str(stem) not in wanted:
            continue
        arr = np.concatenate([np.load(p) for p in g["path"].tolist()], axis=0)
        feat, n = cimil.sample_frames(arr, T)
        Xs.append(feat.astype(np.float16))
        ys.append(cimil.video_label(ds, str(g["label"].iloc[0])))
        lens.append(n)
        stems.append(stem)
    return (np.stack(Xs), np.asarray(ys, dtype=np.int64),
            np.asarray(lens, dtype=np.int64), np.asarray(stems, dtype=object))


def prepare(ds, args):
    tag = args.teacher_tag or ("cbs15" if ds == "ucf" else "cbsms")
    ttr, tstems = cimil.build_teacher_scores(
        ds, "train", args.T, args.device, max_videos=args.n_teacher,
        tag=f"{tag}_N{args.n_teacher}")
    Xtr, ytr, ltr, strtr = build_selected_train(ds, args.T, tstems)
    Xte, yte, lte, strte = cimil.build_cache(ds, "test", args.T)
    tte, teststems = cimil.build_teacher_scores(
        ds, "test", args.T, args.device, tag=tag)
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
    gt = np.load(cimil.ROOT / "list" / cimil.CFG[ds]["gt"])
    offsets = np.concatenate([[0], np.cumsum(fl_s * 16)]).astype(np.int64)
    gt_videos = [(gt[offsets[i]:offsets[i + 1]] > 0.5).astype(np.uint8)
                 for i in range(len(fl_s))]
    return dict(ds=ds, scene=scene, anchor_tr=anchor_tr, anchor_te=anchor_te,
                train_cache=(Xs, ys, ls, ttr), test_cache=(Xte, yte, lte),
                test_teacher=tte, fq_s=fq_s, fl_s=fl_s,
                gt_videos=gt_videos, gt_global=gt)


def save_scores(ds, seed, scores, lens):
    path = OUT / f"bg_hv_scores_{ds}_seed{seed}.npz"
    payload = {}
    for name, arrs in scores.items():
        for i, a in enumerate(arrs):
            payload[f"{name}__{i:04d}"] = np.asarray(a, dtype=np.float32)
    payload["lengths"] = np.asarray(lens, dtype=np.int64)
    np.savez_compressed(path, **payload)
    return str(path)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ucf", "xd"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=["full", "no_hv", "no_cf"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bg-epochs", type=int, default=5)
    ap.add_argument("--bg-kernel", type=int, default=31)
    ap.add_argument("--bg-batch", type=int, default=8)
    ap.add_argument("--bg-lr", type=float, default=1e-3)
    ap.add_argument("--bg-mix", type=float, default=1.0)
    ap.add_argument("--anchor-blend", type=float, default=0.5)
    ap.add_argument("--bounded-gate", action="store_true", default=False)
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
    ap.add_argument("--bootstrap-seed", type=int, default=2027)
    ap.add_argument("--out-name", default="bg_hv_cei_results.json")
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.device = args.device if torch.cuda.is_available() else "cpu"
    return args


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / args.out_name
    if args.resume and out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        report["settings"] = vars(args)
    else:
        report = {"settings": vars(args), "results": {}}
    for seed in args.seeds:
        args.seed = seed
        for ds in args.datasets:
            t0 = time.time()
            print(f"\n===== {ds} seed {seed} BG-HV-CEI =====", flush=True)
            bundle = prepare(ds, args)
            bg, bg_scale, ztr, ctr = pretrain_background(
                ds, seed, args, bundle["scene"], bundle["train_cache"])
            rtr = residual_arrays(bg, ztr, ctr, bundle["train_cache"][2],
                                  bg_scale, args.device)
            anchor_tr = refine_anchors(bundle["anchor_tr"], rtr,
                                       bundle["train_cache"][2],
                                       blend=args.anchor_blend)
            Xte, yte, lte = bundle["test_cache"]
            means_te = np.asarray(Xte, dtype=np.float32).mean(axis=1)
            cte = (means_te - bundle["scene"]["mu"]) @ bundle["scene"]["U"]
            zte = np.asarray(Xte, dtype=np.float32) - \
                cte[:, None, :] @ bundle["scene"]["U"].T
            rte = residual_arrays(bg, zte, cte, lte, bg_scale, args.device)
            anchor_te = refine_anchors(bundle["anchor_te"], rte, lte,
                                       blend=args.anchor_blend)
            teacher = cimil.full_resolution_scores(
                bundle["fq_s"], bundle["fl_s"], lte,
                [np.zeros(len(d), dtype=np.float32) for d in bundle["fq_s"]],
                args.full_smooth)
            scores, scales = {"teacher": teacher}, {"teacher": 0.0}
            for variant in args.variants:
                model = train_one(ds, seed, args, bundle["scene"], bg, bg_scale,
                                  bundle["train_cache"], anchor_tr, variant)
                deltas, scale = get_deltas(model, Xte, lte, args,
                                           bundle["scene"], anchor_te,
                                           bundle["test_teacher"])
                full = cimil.full_resolution_scores(
                    bundle["fq_s"], bundle["fl_s"], lte, deltas,
                    args.full_smooth)
                scores[variant] = full
                scales[variant] = round(float(scale), 4)
                print(f"  {variant}: {sup.exact_metrics(ds, full)} "
                      f"event_scale={scale:.4f}", flush=True)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            scores_file = save_scores(ds, seed, scores, bundle["fl_s"])
            entry = {
                "seconds": round(time.time() - t0, 1),
                "metrics": {k: sup.exact_metrics(ds, v) for k, v in scores.items()},
                "event_scale": scales,
                "event_metrics": sup.event_table(ds, scores, bundle["gt_videos"]),
                "scores_file": scores_file,
                "bg_scale": round(float(bg_scale), 4),
                "bg_residual_norm": round(float(1.0 / bg_scale), 6),
            }
            if "full" in scores:
                entry["paired_video_bootstrap"] = {
                    f"full_vs_{v}": sup.paired_video_bootstrap(
                        ds, bundle, scores["full"], scores[v],
                        args.bootstrap, args.bootstrap_seed + seed)
                    for v in ("no_hv", "no_cf") if v in scores
                }
            report["results"].setdefault(ds, {})[str(seed)] = entry
            with open(OUT / args.out_name, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"  done in {entry['seconds']}s", flush=True)
    print("Wrote", OUT / args.out_name, flush=True)


if __name__ == "__main__":
    main()
