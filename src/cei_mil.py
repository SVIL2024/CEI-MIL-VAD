"""CEI-MIL: Causal Event-Invariant Multiple Instance Learning.

Methodological contribution
---------------------------
A video-level weak label states that an anomalous video contains at least one
temporal *event*, not a set of independent anomalous frames. Learning free
Gaussian event kernels from video labels alone is non-identifiable: with only
one bag label, infinitely many (center, width, intensity) configurations give
the same likelihood, so the kernels collapse (our CEC-MIL prototype: event
scale ~= 0.1).

CEI-MIL closes this identifiability gap with **pseudo-event anchoring**: the
frozen causal teacher's smoothed scores are converted into continuous high-score
runs that fix the event center and width. Only the event intensity is learned
and supervised by the video label. A causal scene-code intervention is imposed
on the event parameters so the event representation is scene-invariant.

Crucially, the event branch is *additive on top of the validated CIMIL v5
model*: with event_scale = 0 the method reduces exactly to CIMIL v5. This makes
the comparison fair and makes the method a strict generalization rather than a
different, weaker baseline.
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


def teacher_kwargs(args, tag):
    """Return the screened teacher weights used for both train and test caches."""
    kw = dict(w1=args.teacher_w1, w2=args.teacher_w2)
    if tag == "cbsms":
        kw.update(dist_tau=args.teacher_tau, dist_alpha=args.teacher_alpha)
    return kw


def pseudo_events(scores, lengths, n_events=4, smooth=5, high_q=0.75,
                  min_frac=0.015, intensity=None, floor=None):
    """Extract pseudo event anchors from the frozen teacher's smoothed scores.

    Returns arrays in normalized time [0,1]: centers, widths, intensity
    targets and validity flags, each of shape [B, n_events].

    ``intensity`` optionally supplies a separate signal for the intensity
    target (same shape as ``scores``), so anchors can be *placed* by one signal
    and *sized* by another. ``floor`` drops runs whose intensity target is
    below that value, which keeps re-anchoring away from noise.
    """
    B = len(scores)
    mus = np.zeros((B, n_events), dtype=np.float32)
    sigs = np.full((B, n_events), 0.03, dtype=np.float32)
    tgts = np.zeros((B, n_events), dtype=np.float32)
    valid = np.zeros((B, n_events), dtype=np.float32)
    for i, s in enumerate(scores):
        L = int(lengths[i])
        q = np.asarray(s, dtype=np.float32)[:L]
        if L < 4:
            continue
        if smooth and int(smooth) > 1:
            k = np.ones(int(smooth), dtype=np.float32) / int(smooth)
            q = np.convolve(q, k, mode="same")
        tgt_src = q
        if intensity is not None:
            tgt_src = np.asarray(intensity[i], dtype=np.float32)[:L]
            if smooth and int(smooth) > 1:
                tgt_src = np.convolve(tgt_src, k, mode="same")
        thr = float(np.quantile(q, high_q))
        high = q >= thr
        runs, st = [], None
        for j, h in enumerate(high):
            if h and st is None:
                st = j
            elif not h and st is not None:
                runs.append((st, j - 1))
                st = None
        if st is not None:
            runs.append((st, L - 1))
        min_len = max(2, int(L * min_frac))
        runs = [(a, b) for a, b in runs if b - a + 1 >= min_len]
        runs = sorted(runs, key=lambda r: float(q[r[0]:r[1] + 1].max()),
                      reverse=True)[:n_events]
        for m, (a, b) in enumerate(runs):
            tgt = float(np.clip(tgt_src[a:b + 1].mean(), 0.0, 1.0))
            if floor is not None and tgt < floor:
                continue
            mus[i, m] = (a + b) / (2.0 * max(1, L - 1))
            sigs[i, m] = max(0.02, (b - a + 1) / (2.0 * L))
            tgts[i, m] = tgt
            valid[i, m] = 1.0
    return mus, sigs, tgts, valid


class EventAnchor(nn.Module):
    """Anchored event generator: only intensity and small offsets are learned."""

    def __init__(self, d_model=128, n_events=4, kernel=31):
        super().__init__()
        self.n_events = int(n_events)
        self.shared = nn.Sequential(nn.Linear(512, d_model), nn.GELU())
        k = int(kernel)
        self.tconv = nn.Sequential(
            nn.Conv1d(d_model, d_model, k, padding=k // 2, groups=d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, 1))
        self.slot = nn.Parameter(torch.randn(self.n_events, d_model) * 0.02)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 3))
        nn.init.normal_(self.head[-1].weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, z, a_mu, a_sig, lengths):
        B, T, _ = z.shape
        device = z.device
        h = self.shared(z)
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
        smap = (alpha[:, :, None] * kernel).sum(dim=1)  # [B, T]
        valid = pos < 1.0
        centered = smap - (smap * valid).sum(dim=1, keepdim=True) / \
            valid.float().sum(dim=1, keepdim=True).clamp(min=1)
        return {"delta": centered, "smap": smap, "mu": mu, "sig": sig,
                "alpha": alpha}


class CEIModel(nn.Module):
    """CIMIL v5 base + additive anchored event branch."""

    def __init__(self, base: nn.Module, event: EventAnchor):
        super().__init__()
        self.base = base
        self.event = event
        self.event_scale = nn.Parameter(torch.tensor(0.3))

    def forward(self, content, raw_mean, strata, mu, U, a_mu, a_sig, args,
                lengths=None):
        out = self.base(content, raw_mean, strata, mu, U, args, lengths=lengths)
        z = out["z_feat"]
        valid = ~out["padding_mask"] if out.get("padding_mask") is not None else None
        ef = self.event(z, a_mu, a_sig, lengths)
        scale = self.event_scale
        out["logits"] = out["logits"] + scale * ef["delta"]
        out["score"] = self.base.bag_score(out["logits"], valid)
        out["event_f"] = ef
        if "logits_cf" in out:
            c_cf = out["c_cf"]
            z_cf = z + c_cf @ U.T
            ec = self.event(z_cf, a_mu, a_sig, lengths)
            out["logits_cf"] = out["logits_cf"] + scale * ec["delta"]
            out["score_cf"] = self.base.bag_score(out["logits_cf"], valid)
            out["event_cf"] = ec
        return out


@torch.no_grad()
def sampled_scores(model, X, y, lengths, teacher, args, scene, local,
                   anchor_t):
    """Per-snippet student probabilities on the sampled training cache."""
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    strata_all = torch.as_tensor(scene["strata"], device=args.device)
    amu_t, asig_t = anchor_t
    model.eval()
    n = len(X)
    out = np.zeros((n, args.T), dtype=np.float32)
    bs = max(1, int(args.batch_size))
    for i in range(0, n, bs):
        xb = torch.as_tensor(X[i:i + bs], device=args.device, dtype=torch.float32)
        lb = torch.as_tensor(np.asarray(lengths[i:i + bs]),
                             device=args.device)
        tb = torch.as_tensor(teacher[i:i + bs], device=args.device,
                             dtype=torch.float32)
        st = strata_all[i:i + bs]
        raw_mean = xb.mean(dim=1)
        xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1)
        res = model(xin, raw_mean, st, mu, U, amu_t[i:i + bs],
                    asig_t[i:i + bs], local, lengths=lb)
        out[i:i + bs] = torch.sigmoid(res["logits"]).cpu().numpy()
    return out


def reanchor(teacher, student, lengths, args):
    """Re-place anchors where the student under-scores relative to the teacher.

    The anchor *location* follows the positive teacher-student gap, so the event
    branch spends capacity on regions the frozen teacher already flags but the
    student currently misses; the intensity target still comes from the teacher,
    so the branch is not free to invent its own level.

    Runs are thresholded relative to each video's peak gap (not a global
    quantile): the gap is clipped at zero, so a quantile over the whole sequence
    would mark every position whenever the student already matches the teacher.
    """
    t = np.asarray(teacher, dtype=np.float32)
    s = np.asarray(student, dtype=np.float32)
    gap = np.clip(t - s, 0.0, None)
    n = len(lengths)
    k = int(args.teacher_smooth)
    ker = np.ones(k, dtype=np.float32) / k if k > 1 else None

    mus = np.zeros((n, args.n_events), dtype=np.float32)
    sigs = np.full((n, args.n_events), 0.03, dtype=np.float32)
    tgts = np.zeros((n, args.n_events), dtype=np.float32)
    valid = np.zeros((n, args.n_events), dtype=np.float32)

    for i in range(n):
        L = int(lengths[i])
        if L < 4:
            continue
        g = gap[i][:L]
        tt = t[i][:L]
        if ker is not None:
            g = np.convolve(g, ker, mode="same")
        peak = float(g.max())
        if peak < args.reanchor_gap:
            continue
        thr = max(0.5 * peak, args.reanchor_gap)
        runs, st = [], None
        for j, h in enumerate(g >= thr):
            if h and st is None:
                st = j
            elif not h and st is not None:
                runs.append((st, j - 1))
                st = None
        if st is not None:
            runs.append((st, L - 1))
        min_len = max(2, int(L * 0.015))
        runs = [(a, b) for a, b in runs if b - a + 1 >= min_len]
        runs.sort(key=lambda r: float(g[r[0]:r[1] + 1].max()), reverse=True)
        m = 0
        for a, b in runs:
            if m >= args.n_events:
                break
            tgt = float(np.clip(tt[a:b + 1].mean(), 0.0, 1.0))
            if tgt < args.reanchor_floor:
                continue
            mus[i, m] = (a + b) / (2.0 * max(1, L - 1))
            sigs[i, m] = max(0.02, (b - a + 1) / (2.0 * L))
            tgts[i, m] = tgt
            valid[i, m] = 1.0
            m += 1
    return mus, sigs, tgts, valid


def train_one(ds, seed, args, scene, cache, anchor, ablate="full"):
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

    # Match CIMIL v5 flags exactly.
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
    elif ablate == "no_grl":
        local.use_grl = False
    elif ablate == "no_group":
        local.use_group = False

    base = cimil.CIMILModel(
        d_in=513, T=args.T, n_strata=args.k, topk=args.topk,
        arch="conv", teacher_input=True, residual_calib=True,
        conv_kernel=args.conv_kernel).to(args.device)
    # Preserve v5's RNG stream: the event module is extra vs. v5, so restore
    # RNG state right after base construction to keep DataLoader shuffling
    # identical to the original CIMIL v5 baseline.
    rng_state = torch.get_rng_state()
    np_rng_state = np.random.get_state()
    event = EventAnchor(d_model=args.d_model, n_events=args.n_events,
                        kernel=args.conv_kernel).to(args.device)
    torch.set_rng_state(rng_state)
    np.random.set_state(np_rng_state)
    model = CEIModel(base, event)
    if ablate == "no_event":
        # Freeze the event branch at exactly zero: this reproduces CIMIL v5.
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
            xb = xb.to(args.device)
            yb = yb.to(args.device)
            tb = tb.to(args.device)
            idx = bidx.to(args.device)
            st = strata_all[idx]
            raw_mean = xb.mean(dim=1)
            xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1)
            out = model(xin, raw_mean, st, mu, U, amu_t[idx], asig_t[idx],
                        local, lengths=lb)
            loss, _ = cimil.causal_loss(out, yb, st, local, tb, lb)
            # Extra event terms.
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
        n_re = int(getattr(args, "reanchor", 0) or 0)
        if (n_re > 0 and ablate != "no_event"
                and (ep + 1) >= args.reanchor_start
                and (ep + 1) % n_re == 0 and (ep + 1) < args.epochs):
            student = sampled_scores(model, X, y, lengths, teacher, args, scene,
                                     local, (amu_t, asig_t))
            a_mu, a_sig, a_tgt, a_valid = reanchor(teacher, student, lengths,
                                                   args)
            amu_t = torch.as_tensor(a_mu, device=args.device, dtype=torch.float32)
            asig_t = torch.as_tensor(a_sig, device=args.device,
                                     dtype=torch.float32)
            atgt_t = torch.as_tensor(a_tgt, device=args.device,
                                     dtype=torch.float32)
            aval_t = torch.as_tensor(a_valid, device=args.device,
                                     dtype=torch.float32)
            print(f"  [{ds} {ablate} seed{seed}] re-anchored at ep {ep+1} "
                  f"cov {float(a_valid.mean()):.3f}", flush=True)
            model.train()
    return model


@torch.no_grad()
def get_deltas(model, X, lengths, args, scene, anchor, teacher):
    """Full teacher-logit residual including the additive event term."""
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    amu_t = torch.as_tensor(anchor[0], device=args.device, dtype=torch.float32)
    asig_t = torch.as_tensor(anchor[1], device=args.device, dtype=torch.float32)
    ds = cimil.BagDataset(X, np.zeros(len(X)), lengths, teacher)
    loader = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False)
    deltas, scales = [], []
    flags = argparse.Namespace(use_residual=True, use_cf=False, use_grl=False,
                               use_group=False, use_temp=False,
                               teacher_input=True)
    for xb, _, lb, tb, bidx in loader:
        xb, tb = xb.to(args.device), tb.to(args.device)
        idx = bidx.to(args.device)
        xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1)
        out = model(xin, xb.mean(dim=1),
                    torch.zeros(len(xb), dtype=torch.long, device=args.device),
                    mu, U, amu_t[idx], asig_t[idx], flags, lengths=lb)
        # Combined residual = base delta + event term. With residual_calib,
        # base logits = logit(teacher) + delta, so subtracting logit(teacher)
        # recovers delta + event term exactly.
        total = out["logits"] - torch.logit(
            tb.squeeze(-1).clamp(1e-4, 1 - 1e-4))
        for i in range(len(xb)):
            L = int(lb[i])
            deltas.append(total[i, :L].cpu().numpy().astype(np.float32))
        scales.append(float(model.event_scale.detach().cpu()))
    return deltas, scales[0] if scales else 0.0


def run_dataset(ds, args):
    t0 = time.time()
    Xtr, ytr, ltr, strtr = cimil.build_cache(ds, "train", args.T)
    Xte, yte, lte, strte = cimil.build_cache(ds, "test", args.T)
    tag = args.teacher_tag or ("cbs15" if ds == "ucf" else "cbsms")
    tr_map = {str(s): i for i, s in enumerate(strtr)}
    te_map = {str(s): i for i, s in enumerate(strte)}
    if tag.startswith(("dsanet", "reba")):
        # Alternative frozen teacher (teacher-agnostic check). Scores come from
        # dsanet_teacher.py / reba_teacher.py, aligned to the same CLIP features
        # and official test order. Head choice follows each source's published
        # metric: DSANet reports XD AP from p2 (hierarchical head); REBA reports
        # UCF 87.69 AUC / XD 84.29 AP from p1 (MIL head).
        source = "dsanet" if tag.startswith("dsanet") else "reba"
        key = "p2" if (source == "dsanet" and ds == "xd") else "p1"
        tr_s, _, tstems = cimil.load_alt_teacher(ds, "train", key, source)
        te_s, _, teststems = cimil.load_alt_teacher(ds, "test", key, source)
        ttr = np.stack([cimil.sample_scores(s, args.T) for s in tr_s])
        tte = np.stack([cimil.sample_scores(s, args.T) for s in te_s])
        fq_all, fl_all, fst_all = cimil.load_alt_teacher(ds, "test", key, source)
    else:
        tkw = teacher_kwargs(args, tag)
        ttr, tstems = cimil.build_teacher_scores(
            ds, "train", args.T, args.device, max_videos=args.n_teacher,
            tag=f"{tag}_N{args.n_teacher}", **tkw)
        tte, teststems = cimil.build_teacher_scores(
            ds, "test", args.T, args.device, tag=tag, **tkw)
        fq_all, fl_all, fst_all = cimil.build_full_teacher_scores(
            ds, "test", args.device, tag=f"{tag}_full", **tkw)
    sel = np.asarray([tr_map[str(s)] for s in tstems], dtype=np.int64)
    selte = np.asarray([te_map[str(s)] for s in teststems], dtype=np.int64)
    ttr = cimil.smooth_valid(ttr, ltr[sel], args.teacher_smooth)
    tte = cimil.smooth_valid(tte, lte[selte], args.teacher_smooth)
    Xs, ys, ls = Xtr[sel], ytr[sel], ltr[sel]
    Xte, lte = Xte[selte], lte[selte]
    scene = cimil.fit_scene_basis(Xs, ys, k=args.k, d=args.d, seed=args.seed)
    anchor_tr = pseudo_events(ttr, ls, n_events=args.n_events,
                              smooth=args.teacher_smooth)
    anchor_te = pseudo_events(tte, lte, n_events=args.n_events,
                              smooth=args.teacher_smooth)

    # Match CIMIL v5 exactly: full teacher scores in test order, no extra
    # smoothing here (full_resolution_scores applies args.full_smooth once).
    fst_map = {str(s): i for i, s in enumerate(fst_all)}
    fsel = np.asarray([fst_map[str(s)] for s in strte[selte]], dtype=np.int64)
    fq_s = [np.asarray(fq_all[int(i)], dtype=np.float32)[: int(fl_all[int(i)])]
            for i in fsel]
    fl_s = fl_all[fsel]

    def evaluate(model):
        deltas, scale = get_deltas(model, Xte, lte, args, scene, anchor_te, tte)
        full = cimil.full_resolution_scores(fq_s, fl_s, lte, deltas,
                                            args.full_smooth)
        return {"full_metrics": cimil.frame_metric(ds, full, args),
                "event_scale": round(float(scale), 4)}

    result = {"seeds": {}, "ablations": {}}
    if not getattr(args, "skip_full", False):
        model = train_one(ds, args.seed, args, scene, (Xs, ys, ls, ttr),
                          anchor_tr, "full")
        result["seeds"][str(args.seed)] = evaluate(model)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    for ab in args.ablate:
        if ab == "full":
            continue
        model = train_one(ds, args.seed, args, scene, (Xs, ys, ls, ttr),
                          anchor_tr, ab)
        result["ablations"][ab] = evaluate(model)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result["seconds"] = round(time.time() - t0, 1)
    result["pseudo_event_coverage"] = round(
        float(anchor_tr[3].sum() / max(1, anchor_tr[3].size)), 4)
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
    ap.add_argument("--n-events", type=int, default=4)
    ap.add_argument("--reanchor", type=int, default=0,
                    help="re-place anchors from teacher-student gap every N epochs (0=off)")
    ap.add_argument("--reanchor-start", type=int, default=4)
    ap.add_argument("--reanchor-floor", type=float, default=0.3,
                    help="minimum teacher intensity for a re-placed anchor")
    ap.add_argument("--reanchor-gap", type=float, default=0.02,
                    help="skip re-anchoring videos whose teacher-student gap is below this")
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
    ap.add_argument("--ablate", nargs="+", default=["no_cf", "no_event"])
    ap.add_argument("--skip-full", action="store_true", default=False)
    ap.add_argument("--out-name", default="cei_mil_results.json")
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
