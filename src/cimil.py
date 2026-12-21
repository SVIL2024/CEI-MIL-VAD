"""Causal Invariant Multiple Instance Learning (CIMIL) for weakly supervised VAD.

This is the methodological replacement for the earlier diagnostic CBS draft.
CIMIL learns a scene-invariant anomaly representation by (i) projecting scene
statistics out of CLIP features, (ii) rewriting counterfactual features through
cross-video scene-code swapping, and (iii) optimizing a MIL objective with
counterfactual consistency, temporal necessity, gradient-reversal scene
decorrelation, and invariant group risk across scene strata.

All statistics used for scene decomposition are estimated on the training split
only. The test split is used only for final evaluation.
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
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from causal_vad import (CausalVadCLIP, GT_FILE, PRIMARY, UCF_MAP, XD_MAP,
                        chunks_from_item, get_prompt_text, make_dataset,
                        score_video, video_label as official_video_label)

ROOT = VADCLIP_ROOT
OUT = PROJECT_ROOT / "results"
FEAT = PROJECT_ROOT / "features"
TMP = PROJECT_ROOT / "tmp"

CFG = {
    "ucf": {
        "train_csv": "ucf_CLIP_rgb.csv",
        "test_csv": "ucf_CLIP_rgbtest.csv",
        "gt": "gt_ucf.npy",
        "primary": "auc1",
    },
    "xd": {
        "train_csv": "xd_CLIP_rgb.csv",
        "test_csv": "xd_CLIP_rgbtest.csv",
        "gt": "gt.npy",
        "primary": "ap2",
    },
}


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def video_stem(path: str) -> str:
    name = Path(path).name
    return re.sub(r"__\d+\.npy$", "", name)


def video_label(ds: str, label: str) -> int:
    if ds == "ucf":
        return 0 if label == "Normal" else 1
    return 0 if str(label).startswith("A") else 1


def sample_frames(arr: np.ndarray, T: int):
    arr = np.asarray(arr, dtype=np.float32)
    n = arr.shape[0]
    if n >= T:
        idx = np.linspace(0, n - 1, T).astype(np.int64)
        return arr[idx], n
    out = np.zeros((T, arr.shape[1]), dtype=np.float32)
    out[:n] = arr
    return out, n


def sample_scores(scores: np.ndarray, T: int):
    """Mirror sample_frames: uniform sample when long, zero-pad when short."""
    scores = np.asarray(scores, dtype=np.float32)
    n = len(scores)
    if n >= T:
        idx = np.linspace(0, n - 1, T).astype(np.int64)
        return scores[idx]
    out = np.zeros(T, dtype=np.float32)
    out[:n] = scores
    return out


def smooth_valid(scores: np.ndarray, lengths: np.ndarray, window: int):
    """Centered moving average that never mixes padded positions."""
    if window is None or int(window) <= 1:
        return scores
    out = np.zeros_like(scores, dtype=np.float32)
    k = np.ones(int(window), dtype=np.float32) / int(window)
    for i, L in enumerate(lengths):
        x = np.asarray(scores[i][: int(L)], dtype=np.float32)
        out[i, : int(L)] = np.convolve(x, k, mode="same")
    return out


def build_cache(ds: str, split: str, T: int, force: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    FEAT.mkdir(parents=True, exist_ok=True)
    cache = FEAT / f"{ds}_{split}_T{T}.npz"
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        return (z["X"], z["y"], z["lengths"], z["stems"])

    cfg = CFG[ds]
    csv = cfg["train_csv"] if split == "train" else cfg["test_csv"]
    df = pd.read_csv(ROOT / "list" / csv)
    Xs, ys, lens, stems = [], [], [], []

    if split == "train":
        for stem, g in df.groupby(df["path"].map(video_stem), sort=True):
            arrays = [np.load(p) for p in g["path"].tolist()]
            arr = np.concatenate(arrays, axis=0)
            feat, n = sample_frames(arr, T)
            Xs.append(feat.astype(np.float16))
            ys.append(video_label(ds, str(g["label"].iloc[0])))
            lens.append(n)
            stems.append(stem)
    else:
        for _, row in df.iterrows():
            arr = np.load(row["path"])
            feat, n = sample_frames(arr, T)
            Xs.append(feat.astype(np.float16))
            ys.append(video_label(ds, str(row["label"])))
            lens.append(n)
            stems.append(video_stem(str(row["path"])))

    X = np.stack(Xs)
    y = np.asarray(ys, dtype=np.int64)
    lengths = np.asarray(lens, dtype=np.int64)
    stems = np.asarray(stems, dtype=object)
    np.savez_compressed(cache, X=X, y=y, lengths=lengths, stems=stems)
    return X, y, lengths, stems


def balanced_video_stems(ds, df, n, seed=0):
    """Select a balanced subset of video stems for teacher scoring."""
    stems = df["path"].map(video_stem)
    labels = df["label"].map(lambda s: video_label(ds, str(s)))
    per_video = pd.DataFrame({"stem": stems, "label": labels}).groupby(
        "stem", sort=True)["label"].first()
    if n is None or n >= len(per_video):
        return per_video.index.tolist()
    rng = np.random.default_rng(seed)
    chosen = []
    for c in (0, 1):
        idx = np.where(per_video.values == c)[0]
        take = min(len(idx), n // 2)
        chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    return per_video.index[np.sort(chosen)].tolist()


@torch.no_grad()
def build_teacher_scores(ds: str, split: str, T: int, device,
                         max_videos=None, force: bool = False,
                         w1: float = 1.0, w2: float = 1.0,
                         dist_tau: float | None = None,
                         dist_alpha: float | None = None,
                         smooth: int = 0, tag: str | None = None):
    """Cache VadCLIP frame scores aligned with CIMIL feature samples."""
    default_tag = "all" if max_videos is None else f"N{max_videos}"
    tag = tag or default_tag
    path = FEAT / f"{ds}_{split}_teacher_T{T}_{tag}.npz"
    if path.exists() and not force:
        z = np.load(path, allow_pickle=True)
        return z["scores"], z["stems"]

    cfg = CFG[ds]
    csv = cfg["train_csv"] if split == "train" else cfg["test_csv"]
    df = pd.read_csv(ROOT / "list" / csv)
    selected = None
    if split == "train":
        selected = set(balanced_video_stems(ds, df, max_videos, seed=0))
    model = CausalVadCLIP(ds, device)
    model.branch_w1 = float(w1)
    model.branch_w2 = float(w2)
    if dist_tau is not None:
        model.dist_tau = float(dist_tau)
        model.dist_alpha = float(dist_alpha)
        model.dist_tau2 = float(np.e)
    prompts = get_prompt_text(UCF_MAP if ds == "ucf" else XD_MAP)
    dataset = make_dataset(ds, split)
    key = "p1" if ds == "ucf" else "p2"
    scores, kept_stems = [], []

    if split == "test":
        # Preserve the official test CSV order: the frame-level GT follows it.
        for idx in range(len(df)):
            visual, label, length = dataset[int(idx)]
            visual, lengths = chunks_from_item(visual, int(length))
            res = score_video(model, visual, lengths, prompts, device,
                              ("factual",), length=int(length))
            arr = res["factual"][key]
            sampled = sample_scores(arr, T)
            scores.append(sampled.astype(np.float16))
            kept_stems.append(video_stem(str(df.iloc[idx]["path"])))
    else:
        groups = df.groupby(df["path"].map(video_stem), sort=True)
        for stem, g in groups:
            if selected is not None and stem not in selected:
                continue
            parts = []
            for idx in g.index.tolist():
                visual, label, length = dataset[int(idx)]
                visual, lengths = chunks_from_item(visual, int(length))
                res = score_video(model, visual, lengths, prompts, device,
                                  ("factual",), length=int(length))
                parts.append(res["factual"][key])
            arr = np.concatenate(parts)
            sampled = sample_scores(arr, T)
            scores.append(sampled.astype(np.float16))
            kept_stems.append(stem)

    out = np.stack(scores)
    np.savez_compressed(path, scores=out, stems=np.asarray(kept_stems, dtype=object))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, np.asarray(kept_stems, dtype=object)


def dsanet_cache_path(ds: str, split: str) -> Path:
    return FEAT / f"{ds}_{split}_dsanet_full.npz"


def load_alt_teacher(ds: str, split: str, key: str, source: str = "dsanet"):
    """Read an alternative frozen-teacher cache (DSANet or REBA).

    Caches are written by ``dsanet_teacher.py`` / ``reba_teacher.py`` as
    ``{ds}_{split}_{source}_full.npz`` and hold full-resolution snippet scores
    aligned to the same CLIP features and official test order. ``key`` is the
    score head; both sources use ``p1`` (MIL head) as their published head,
    while ``p2`` (class/hierarchical head) is kept for ablation.
    """
    path = FEAT / f"{ds}_{split}_{source}_full.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing; run {source}_teacher.py --stage score first")
    z = np.load(path, allow_pickle=True)
    scores = [np.asarray(x, dtype=np.float32) for x in z[key]]
    return scores, z["lengths"], z["stems"]


def load_dsanet_teacher(ds: str, split: str, key: str):
    """Back-compat wrapper around :func:`load_alt_teacher` for DSANet."""
    return load_alt_teacher(ds, split, key, source="dsanet")


@torch.no_grad()
def build_full_teacher_scores(ds: str, split: str, device,
                              w1: float = 1.0, w2: float = 1.0,
                              dist_tau: float | None = None,
                              dist_alpha: float | None = None,
                              tag: str = "full", force: bool = False):
    """Cache unsubsampled VadCLIP scores for official full-sequence evaluation."""
    path = FEAT / f"{ds}_{split}_teacher_{tag}.npz"
    if path.exists() and not force:
        z = np.load(path, allow_pickle=True)
        return z["scores"], z["lengths"], z["stems"]

    cfg = CFG[ds]
    csv = cfg["train_csv"] if split == "train" else cfg["test_csv"]
    df = pd.read_csv(ROOT / "list" / csv)
    model = CausalVadCLIP(ds, device)
    model.branch_w1 = float(w1)
    model.branch_w2 = float(w2)
    if dist_tau is not None:
        model.dist_tau = float(dist_tau)
        model.dist_alpha = float(dist_alpha)
        model.dist_tau2 = float(np.e)
    prompts = get_prompt_text(UCF_MAP if ds == "ucf" else XD_MAP)
    dataset = make_dataset(ds, split)
    key = "p1" if ds == "ucf" else "p2"
    scores, lengths, stems = [], [], []
    for idx in range(len(df)):
        visual, label, length = dataset[int(idx)]
        visual, chunks = chunks_from_item(visual, int(length))
        res = score_video(model, visual, chunks, prompts, device,
                          ("factual",), length=int(length))
        scores.append(res["factual"][key].astype(np.float32))
        lengths.append(int(length))
        stems.append(video_stem(str(df.iloc[idx]["path"])))
    np.savez_compressed(path, scores=np.asarray(scores, dtype=object),
                        lengths=np.asarray(lengths, dtype=np.int64),
                        stems=np.asarray(stems, dtype=object))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scores, np.asarray(lengths), np.asarray(stems)


def expand_residual(delta: np.ndarray, sampled_length: int, full_length: int):
    """Map a T-position residual back to an unsubsampled frame sequence."""
    src = np.asarray(delta[: int(sampled_length)], dtype=np.float32)
    if src.size == 0:
        return np.zeros(int(full_length), dtype=np.float32)
    idx = np.linspace(0, int(full_length) - 1, len(src)).astype(np.int64)
    return np.interp(np.arange(int(full_length)), idx, src).astype(np.float32)


class BagDataset(Dataset):
    """Raw CLIP features; normalization is handled inside the transformer."""

    def __init__(self, X, y, lengths, teacher=None):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.lengths = torch.from_numpy(np.asarray(lengths, dtype=np.int64))
        if teacher is None:
            teacher = np.zeros((len(self.y), self.X.shape[1]), dtype=np.float32)
        self.teacher = torch.from_numpy(np.asarray(teacher, dtype=np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i], self.lengths[i], self.teacher[i], i


# --------------------------------------------------------------------------- #
# Causal components
# --------------------------------------------------------------------------- #
def fit_scene_basis(X, y, k=8, d=8, seed=0):
    """Fit the scene subspace from NORMAL videos only.

    Using all classes would let anomaly categories leak into the scene basis,
    which removes the very signal the detector needs. Normal-only estimation
    keeps the scene factor semantically distinct from anomaly semantics.
    """
    means = np.asarray(X, dtype=np.float32).mean(axis=1)
    y = np.asarray(y)
    normal = y == 0
    means_norm = means[normal]
    mu = means_norm.mean(axis=0)
    _, _, Vt = np.linalg.svd(means_norm - mu, full_matrices=False)
    U = Vt[:d].T.astype(np.float32)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(means_norm)
    strata = km.predict(means).astype(np.int64)
    return {
        "mu": mu,
        "U": U,
        "km": km,
        "strata": strata,
        "train_means": means,
    }


def scene_codes(x, mu, U):
    return (x - mu) @ U


def content_from_scene(x, mu, U, c):
    return x - c @ U.T


def swap_scene_codes(c, strata, generator=None):
    B = len(c)
    if generator is None:
        generator = torch.Generator(device=c.device)
        generator.manual_seed(int(time.time() * 1000) % (2**31 - 1))
    perm = torch.randperm(B, device=c.device, generator=generator)
    if strata is not None:
        for b in range(B):
            cand = torch.nonzero(strata != strata[b], as_tuple=True)[0]
            if cand.numel() > 0:
                j = torch.randint(0, cand.numel(), (1,), generator=generator,
                                  device=c.device).item()
                perm[b] = cand[j]
    return c[perm]


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


class CIMILModel(nn.Module):
    def __init__(self, d_in=512, d_model=128, nhead=4, layers=2, T=128,
                 n_strata=8, dropout=0.1, topk=16, arch="linear",
                 teacher_input=False, residual_calib=False,
                 residual_gate=False, conv_kernel=15, bag_offset=False,
                 multi_scale=False):
        super().__init__()
        self.T = int(T)
        self.topk = int(topk)
        self.arch = arch
        self.teacher_input = teacher_input
        self.residual_calib = residual_calib
        self.residual_gate = residual_gate
        self.bag_offset = bag_offset
        self.multi_scale = bool(multi_scale)
        feat_dim = 512
        head_in = d_model + (1 if teacher_input else 0)
        # A shared projection is used by both the anomaly head and the scene
        # adversary, so the gradient reversal signal can actually shape the
        # representation consumed by the MIL scorer.
        self.shared = nn.Sequential(nn.Linear(feat_dim, d_model), nn.GELU())
        if arch in ("linear", "conv"):
            if arch == "conv":
                k = int(conv_kernel)
                self.temp_conv = nn.Sequential(
                    nn.Conv1d(d_model, d_model, k, padding=k // 2,
                              groups=d_model),
                    nn.GELU(),
                    nn.Conv1d(d_model, d_model, 1))
                if self.multi_scale:
                    self.scale_convs = nn.ModuleList([
                        nn.Conv1d(d_model, d_model, sk, padding=sk // 2,
                                  groups=d_model)
                        for sk in (15, 31, 63)
                    ])
                    self.scale_fuse = nn.Sequential(
                        nn.Linear(3 * d_model, d_model), nn.GELU())
            self.instance_head = nn.Linear(head_in, 1)
        elif arch == "mlp":
            self.instance_head = nn.Sequential(
                nn.Linear(head_in, d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model, 1))
        else:
            self.proj = nn.Linear(feat_dim, d_model)
            self.pos = nn.Parameter(torch.randn(1, T, d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Sequential(
                nn.Linear(head_in, d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model, 1))
        self.scene_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_strata))
        if bag_offset:
            self.offset_head = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
            nn.init.zeros_(self.offset_head[-1].weight)
            nn.init.zeros_(self.offset_head[-1].bias)
        if residual_calib:
            if arch in ("linear", "conv"):
                nn.init.zeros_(self.instance_head.weight)
                nn.init.zeros_(self.instance_head.bias)
            elif arch == "mlp":
                nn.init.zeros_(self.instance_head[-1].weight)
                nn.init.zeros_(self.instance_head[-1].bias)
            else:
                nn.init.zeros_(self.head[-1].weight)
                nn.init.zeros_(self.head[-1].bias)

    def _delta(self, z_feat, tscore):
        h = self.shared(z_feat)
        if self.arch == "conv":
            h_t = h.transpose(1, 2)
            if self.multi_scale:
                hs = [conv(h_t) for conv in self.scale_convs]
                h = self.scale_fuse(torch.cat(hs, dim=1).transpose(1, 2))
            else:
                h = self.temp_conv(h_t).transpose(1, 2)
        if tscore is not None:
            inp = torch.cat([h, tscore], dim=-1)
        else:
            inp = h
        if self.arch in ("linear", "conv"):
            return self.instance_head(inp).squeeze(-1), h
        if self.arch == "mlp":
            return self.instance_head(inp).squeeze(-1), h
        enc = self.proj(z_feat) + self.pos[:, : z_feat.shape[1]]
        enc = self.norm(self.encoder(enc))
        if tscore is not None:
            enc = torch.cat([enc, tscore], dim=-1)
        return self.head(enc).squeeze(-1), h

    def encode(self, x, padding_mask=None):
        if self.teacher_input:
            feat, tscore = x[..., :-1], x[..., -1:]
        else:
            feat, tscore = x, None
        delta, _ = self._delta(feat, tscore)
        if self.teacher_input and self.residual_calib:
            t = tscore.squeeze(-1).clamp(1e-4, 1 - 1e-4)
            logits = torch.logit(t) + delta
        else:
            logits = delta
        if padding_mask is not None:
            logits = logits.masked_fill(padding_mask, -1e4)
        return logits

    def bag_score(self, logits, valid_mask=None):
        if valid_mask is None:
            k = min(self.topk, logits.shape[1])
            vals, _ = torch.topk(logits, k, dim=1)
            return vals.mean(dim=1)
        out = []
        for i in range(logits.shape[0]):
            v = logits[i][valid_mask[i]]
            k = min(self.topk, int(v.numel()))
            out.append(torch.topk(v, k)[0].mean())
        return torch.stack(out)

    def _logits_from_feat(self, z_feat, tscore):
        delta, h = self._delta(z_feat, tscore)
        if self.teacher_input and self.residual_calib:
            t = tscore.squeeze(-1).clamp(1e-4, 1 - 1e-4)
            if self.residual_gate:
                delta = delta * (4.0 * t * (1.0 - t))
            logits = torch.logit(t) + delta
        else:
            logits = delta
        if self.bag_offset:
            offset = self.offset_head(h.mean(dim=1)).squeeze(-1)
            logits = logits + offset[:, None]
        return logits, delta, h

    def forward(self, content, raw_mean, strata, mu, U, args, training=True,
                lengths=None):
        if getattr(args, "teacher_input", False):
            feat, tscore = content[..., :-1], content[..., -1:]
        else:
            feat, tscore = content, None

        c = scene_codes(feat, mu, U)
        z_feat = feat - c @ U.T if args.use_residual else feat
        padding_mask = None
        if lengths is not None:
            pos = torch.arange(z_feat.shape[1], device=z_feat.device)[None, :]
            padding_mask = pos >= lengths.to(z_feat.device)[:, None]

        logits, delta, h = self._logits_from_feat(z_feat, tscore)
        valid = ~padding_mask if padding_mask is not None else None
        score = self.bag_score(logits, valid)
        outputs = {"logits": logits, "delta": delta, "score": score,
                   "z_feat": z_feat, "c": c, "padding_mask": padding_mask}

        if args.use_cf:
            with torch.no_grad():
                c_cf = swap_scene_codes(c.detach(), strata)
            if args.use_residual:
                z_cf_feat = z_feat + c_cf @ U.T
            else:
                z_cf_feat = z_feat - c @ U.T + c_cf @ U.T
            logits_cf, delta_cf, _ = self._logits_from_feat(z_cf_feat, tscore)
            score_cf = self.bag_score(logits_cf, valid)
            outputs.update({"logits_cf": logits_cf, "delta_cf": delta_cf,
                            "score_cf": score_cf, "c_cf": c_cf})

        if args.use_temp:
            perm = torch.randperm(z_feat.shape[1], device=z_feat.device)
            z_perm_feat = z_feat[:, perm]
            if args.use_cf:
                c_cf = outputs["c_cf"]
                if args.use_residual:
                    z_perm_feat = z_perm_feat + c_cf @ U.T
                else:
                    z_perm_feat = z_perm_feat - c @ U.T + c_cf @ U.T
            tscore_perm = (tscore[:, perm] if tscore is not None else None)
            logits_perm, _, _ = self._logits_from_feat(z_perm_feat, tscore_perm)
            perm_valid = (~padding_mask[:, perm]
                          if padding_mask is not None else None)
            score_perm = self.bag_score(logits_perm, perm_valid)
            outputs.update({"score_perm": score_perm,
                            "logits_perm": logits_perm, "perm": perm})

        if args.use_grl:
            h_pool = h.mean(dim=1)
            rev = GradReverse.apply(h_pool, args.grl_lambda)
            scene_logits = self.scene_head(rev)
            outputs["scene_logits"] = scene_logits
        return outputs


def causal_loss(outputs, y, strata, args, teacher, lengths):
    """Frame-level causal distillation with invariance constraints.

    The residual is trained as a relative re-ranking term: a strong per-video
    centering penalty prevents it from becoming a uniform score shift, which
    was the main cause of the previous version underperforming the teacher.
    """
    device = y.device
    yf = y.float()
    target = teacher.clamp(0.01, 0.99)
    delta = outputs["delta"]
    T = delta.shape[1]
    pos = torch.arange(T, device=device)[None, :]
    lengths = lengths.to(device).clamp(min=1)
    mask = pos < lengths[:, None]
    n_valid = mask.float().sum().clamp(min=1.0)

    frame_bce_map = F.binary_cross_entropy_with_logits(
        outputs["logits"], target, reduction="none")
    frame_bce_raw = (frame_bce_map * mask).sum() / n_valid
    frame_bce = args.frame_lambda * frame_bce_raw
    video_bce = F.binary_cross_entropy_with_logits(outputs["score"], yf)
    loss = frame_bce + args.video_lambda * video_bce

    if getattr(args, "residual_calib", False):
        loss = loss + args.delta_lambda * (delta.pow(2) * mask).sum() / n_valid
        center = (delta * mask).sum(dim=1) / lengths.float()
        loss = loss + args.delta_center_lambda * center.pow(2).mean()
    if getattr(args, "bag_offset", False):
        anchor = torch.logit(target) + delta
        shift = ((outputs["logits"] - anchor) * mask).sum(dim=1) / lengths.float()
        loss = loss + args.bag_offset_lambda * shift.pow(2).mean()
    per_video = (frame_bce_map * mask).sum(dim=1) / lengths.float()

    if args.use_cf:
        cf_bce_map = F.binary_cross_entropy_with_logits(
            outputs["logits_cf"], target, reduction="none")
        cf_bce_raw = (cf_bce_map * mask).sum() / n_valid
        cf_bce = args.cf_lambda * cf_bce_raw
        inv = ((delta - outputs["delta_cf"].detach()).pow(2) * mask).sum() / n_valid
        loss = loss + cf_bce + args.inv_lambda * inv
        per_video = per_video + (cf_bce_map * mask).sum(dim=1) / lengths.float()
    else:
        cf_bce_raw = torch.zeros((), device=device)
        cf_bce = torch.zeros((), device=device)
        inv = torch.zeros((), device=device)

    if args.use_temp:
        perm = outputs["perm"]
        perm_mask = mask[:, perm]
        temp_bce_map = F.binary_cross_entropy_with_logits(
            outputs["logits_perm"], target[:, perm], reduction="none")
        temp_bce_raw = (temp_bce_map * perm_mask).sum() / n_valid
        temp_bce = args.temp_bce_lambda * temp_bce_raw
        p = torch.sigmoid(outputs["score"])
        p_perm = torch.sigmoid(outputs["score_perm"])
        score_gap = p - p_perm
        gap = (yf * F.relu(args.temp_margin - score_gap) +
               (1 - yf) * F.relu(score_gap - args.temp_margin)).mean()
        loss_temp = args.temp_lambda * (temp_bce + gap)
        loss = loss + loss_temp
    else:
        temp_bce_raw = torch.zeros((), device=device)
        temp_bce = torch.zeros((), device=device)
        loss_temp = torch.zeros((), device=device)

    if args.use_group:
        vals = []
        for k in torch.unique(strata):
            m = strata == k
            if int(m.sum()) > 1:
                vals.append(per_video[m].mean())
        group_var = torch.stack(vals).var() if len(vals) > 1 else torch.zeros(
            (), device=device)
        loss = loss + args.group_lambda * group_var
    else:
        group_var = torch.zeros((), device=device)

    if args.use_grl:
        scene_loss = F.cross_entropy(outputs["scene_logits"], strata)
        loss = loss + scene_loss
    else:
        scene_loss = torch.zeros((), device=device)

    return loss, {
        "frame": float(frame_bce_raw.detach()),
        "video": float(video_bce.detach()),
        "cf": float(cf_bce_raw.detach()),
        "inv": float(inv.detach()),
        "temp": float(temp_bce_raw.detach()),
        "group": float(group_var.detach()),
        "scene": float(scene_loss.detach()),
    }


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one(ds, seed, args, scene, cache, ablate="full"):
    set_seed(seed)
    X, y, lengths, teacher = cache
    ds_train = BagDataset(X, y, lengths, teacher)
    loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                        drop_last=False, num_workers=0)
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)

    flags = dict(use_residual=True, use_cf=True, use_grl=True,
                 use_group=True, use_temp=True)
    if ablate == "raw":
        flags = dict(use_residual=False, use_cf=False, use_grl=False,
                     use_group=False, use_temp=False)
    elif ablate == "no_resid":
        flags["use_residual"] = False
    elif ablate == "no_cf":
        flags["use_cf"] = False
    elif ablate == "no_grl":
        flags["use_grl"] = False
    elif ablate == "no_group":
        flags["use_group"] = False
    elif ablate == "no_temp":
        flags["use_temp"] = False

    local = argparse.Namespace(**vars(args))
    for k, v in flags.items():
        setattr(local, k, v)

    model = CIMILModel(d_in=513 if args.teacher_input else 512,
                       T=args.T, n_strata=args.k, topk=args.topk,
                       arch=args.arch, teacher_input=args.teacher_input,
                       residual_calib=args.residual_calib,
                       residual_gate=args.residual_gate,
                       conv_kernel=args.conv_kernel,
                       bag_offset=args.bag_offset,
                       multi_scale=getattr(args, "multi_scale", False)).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    strata_all = torch.as_tensor(scene["strata"], device=args.device)
    model.train()
    best_train = 1e9
    for ep in range(args.epochs):
        # Ramp the scene adversary as in domain-adversarial training. A fixed
        # large reverse gradient destabilizes the temporal residual head on
        # some seeds, while a gradual ramp keeps the invariance signal useful.
        p = ep / max(1, args.epochs - 1)
        local.grl_lambda = args.grl_lambda * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
        total, parts = 0.0, {"frame": 0.0, "video": 0.0, "cf": 0.0,
                             "inv": 0.0, "temp": 0.0, "group": 0.0,
                             "scene": 0.0}
        n = 0
        for xb, yb, lb, tb, bidx in loader:
            xb = xb.to(args.device)
            yb = yb.to(args.device)
            tb = tb.to(args.device)
            B = len(yb)
            # Use the true inferred scene stratum of each training video.
            # Sampling random strata here made the counterfactual swap invalid.
            st = strata_all[bidx.to(args.device)]
            raw_mean = xb.mean(dim=1)
            xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1) if local.teacher_input else xb
            out = model(xin, raw_mean, st, mu, U, local, lengths=lb)
            loss, part = causal_loss(out, yb, st, local, tb, lb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach()) * B
            for k in parts:
                parts[k] += part[k] * B
            n += B
        sched.step()
        if total / n < best_train:
            best_train = total / n
        if (ep + 1) % 5 == 0 or ep == 0:
            avg_parts = {k: round(v / n, 4) for k, v in parts.items()}
            print(f"  [{ds} {ablate} seed{seed}] ep {ep+1}/{args.epochs} "
                  f"loss {total/n:.4f} parts {avg_parts}", flush=True)
    return model, {"best_train_loss": round(best_train, 5)}


@torch.no_grad()
def predict_scores(model, X, lengths, args, scene, offset=None, teacher=None):
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    if teacher is None:
        teacher = np.zeros((len(X), X.shape[1]), dtype=np.float32)
    ds = BagDataset(X, np.zeros(len(X)), lengths, teacher)
    loader = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False)
    outs = []
    for xb, _, lb, tb, _ in loader:
        xb = xb.to(args.device)
        tb = tb.to(args.device)
        if offset is not None:
            xb = xb + offset.to(args.device)
        raw_mean = xb.mean(dim=1)
        st = torch.zeros(len(xb), dtype=torch.long, device=args.device)
        xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1) if args.teacher_input else xb
        flags = argparse.Namespace(use_residual=True, use_cf=False, use_grl=False,
                                   use_group=False, use_temp=False,
                                   teacher_input=args.teacher_input)
        out = model(xin, raw_mean, st, mu, U, flags, training=False)
        logits = out["logits"]
        for i, L in enumerate(lb.tolist()):
            outs.append(torch.sigmoid(logits[i, : int(L)]).cpu().numpy())
    return outs


@torch.no_grad()
def predict_deltas(model, X, lengths, args, scene, teacher=None, offset=None):
    """Return the learned frame-level residual on valid sampled positions."""
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    if teacher is None:
        teacher = np.zeros((len(X), X.shape[1]), dtype=np.float32)
    ds = BagDataset(X, np.zeros(len(X)), lengths, teacher)
    loader = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False)
    outs = []
    for xb, _, lb, tb, _ in loader:
        xb = xb.to(args.device)
        tb = tb.to(args.device)
        if offset is not None:
            xb = xb + offset.to(args.device)
        st = torch.zeros(len(xb), dtype=torch.long, device=args.device)
        xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1) if args.teacher_input else xb
        flags = argparse.Namespace(use_residual=True, use_cf=False, use_grl=False,
                                   use_group=False, use_temp=False,
                                   teacher_input=args.teacher_input)
        out = model(xin, xb.mean(dim=1), st, mu, U, flags, training=False)
        total = out["delta"]
        if getattr(args, "bag_offset", False):
            anchor = torch.logit(tb.clamp(1e-4, 1 - 1e-4))
            bag_off = (out["logits"] - anchor - out["delta"]).mean(
                dim=1, keepdim=True)
            total = total + bag_off
        for i, L in enumerate(lb.tolist()):
            outs.append(total[i, : int(L)].cpu().numpy())
    return outs


def frame_metric(ds, scores, args):
    flat = np.repeat(np.concatenate(scores), 16)
    gt = np.load(ROOT / "list" / CFG[ds]["gt"])
    n = min(len(flat), len(gt))
    flat, gt = flat[:n], gt[:n]
    return {
        "auc1": round(float(roc_auc_score(gt, flat)), 4),
        "ap1": round(float(average_precision_score(gt, flat)), 4),
        "auc2": round(float(roc_auc_score(gt, flat)), 4),
        "ap2": round(float(average_precision_score(gt, flat)), 4),
    }


def primary(metrics, ds):
    key = CFG[ds]["primary"]
    return metrics[key]


def full_resolution_scores(full_scores, full_lengths, sampled_lengths, deltas,
                           smooth=0):
    """Add interpolated sampled residual to unsubsampled teacher probabilities."""
    out = []
    for q, L, sl, d in zip(full_scores, full_lengths, sampled_lengths, deltas):
        q = np.asarray(q, dtype=np.float32)[: int(L)]
        e = expand_residual(d, int(sl), int(L))
        z = np.clip(q, 1e-4, 1 - 1e-4)
        logits = np.log(z / (1 - z)) + e
        s = 1.0 / (1.0 + np.exp(-logits))
        if smooth is not None and int(smooth) > 1:
            k = np.ones(int(smooth), dtype=np.float32) / int(smooth)
            s = np.convolve(s, k, mode="same")
        out.append(s.astype(np.float32))
    return out


def scene_probe(scene, X, y, T, seed=0):
    """Probe scene predictability on normal videos only."""
    means = np.asarray(X, dtype=np.float32).mean(axis=1)
    y = np.asarray(y)
    normal = np.where(y == 0)[0]
    U = scene["U"]
    mu = scene["mu"]
    c = (means - mu) @ U
    content = means - c @ U.T
    labels = scene["strata"]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(normal))
    cut = int(0.7 * len(idx))
    tr, te = normal[idx[:cut]], normal[idx[cut:]]
    out = {}
    for name, feat in (("raw", means), ("deconfounded", content)):
        clf = LogisticRegression(max_iter=1000, random_state=seed).fit(feat[tr], labels[tr])
        out[name] = round(float(clf.score(feat[te], labels[te])), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ucf", "xd"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--arch", choices=["linear", "conv", "mlp", "transformer"], default="linear")
    ap.add_argument("--conv-kernel", type=int, default=15)
    ap.add_argument("--multi-scale", action="store_true")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--video-lambda", type=float, default=0.1)
    ap.add_argument("--frame-lambda", type=float, default=0.1)
    ap.add_argument("--cf-lambda", type=float, default=0.1)
    ap.add_argument("--temp-bce-lambda", type=float, default=0.0)
    ap.add_argument("--delta-center-lambda", type=float, default=1.0)
    ap.add_argument("--inv-lambda", type=float, default=0.2)
    ap.add_argument("--temp-lambda", type=float, default=0.2)
    ap.add_argument("--temp-margin", type=float, default=0.05)
    ap.add_argument("--group-lambda", type=float, default=0.1)
    ap.add_argument("--grl-lambda", type=float, default=0.5)
    ap.add_argument("--ablate", nargs="+",
                    default=["full", "raw", "no_cf", "no_grl", "no_group",
                             "no_temp", "no_resid"])
    ap.add_argument("--teacher-input", action="store_true")
    ap.add_argument("--residual-calib", action="store_true")
    ap.add_argument("--residual-gate", action="store_true")
    ap.add_argument("--bag-offset", action="store_true")
    ap.add_argument("--bag-offset-lambda", type=float, default=0.001)
    ap.add_argument("--delta-lambda", type=float, default=0.01)
    ap.add_argument("--n-teacher", type=int, default=400)
    ap.add_argument("--teacher-w1", type=float, default=1.0)
    ap.add_argument("--teacher-w2", type=float, default=1.0)
    ap.add_argument("--teacher-tau", type=float, default=None)
    ap.add_argument("--teacher-alpha", type=float, default=None)
    ap.add_argument("--teacher-smooth", type=int, default=0)
    ap.add_argument("--teacher-tag", default=None)
    ap.add_argument("--teacher-tag-train", default=None)
    ap.add_argument("--out-name", default="cimil_results.json")
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--eval-full", action="store_true")
    ap.add_argument("--full-smooth", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 1
        args.seeds = [0]
        args.ablate = ["full"]
    args.device = args.device if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"settings": vars(args), "results": {}}

    for ds in args.datasets:
        t0 = time.time()
        print(f"\n===== {ds} =====", flush=True)
        Xtr, ytr, ltr, strtr = build_cache(ds, "train", args.T)
        Xte, yte, lte, strte = build_cache(ds, "test", args.T)
        print(f"[{ds}] building/loading teacher scores", flush=True)
        teacher_kwargs = dict(w1=args.teacher_w1, w2=args.teacher_w2,
                              dist_tau=args.teacher_tau,
                              dist_alpha=args.teacher_alpha)
        if args.teacher_tag is None:
            train_tag = None
        elif args.teacher_tag_train is not None:
            train_tag = args.teacher_tag_train
        elif args.n_teacher is None:
            train_tag = f"{args.teacher_tag}_all"
        else:
            train_tag = f"{args.teacher_tag}_N{args.n_teacher}"
        ttr, tstems = build_teacher_scores(ds, "train", args.T, args.device,
                                           max_videos=args.n_teacher,
                                           tag=train_tag, **teacher_kwargs)
        tte, teststems = build_teacher_scores(ds, "test", args.T, args.device,
                                              tag=args.teacher_tag,
                                              **teacher_kwargs)
        sel = np.array([np.where(strtr == s)[0][0] for s in tstems], dtype=np.int64)
        Xtr, ytr, ltr = Xtr[sel], ytr[sel], ltr[sel]
        sel_te = np.array([np.where(strte == s)[0][0]
                           for s in teststems], dtype=np.int64)
        Xte, yte, lte = Xte[sel_te], yte[sel_te], lte[sel_te]
        if args.teacher_smooth > 1:
            ttr = smooth_valid(ttr, ltr, args.teacher_smooth)
            tte = smooth_valid(tte, lte, args.teacher_smooth)
        scene = fit_scene_basis(Xtr, ytr, k=args.k, seed=0)
        probe = scene_probe(scene, Xtr, ytr, args.T)
        entry = {"scene_probe": probe, "seeds": {}, "ablations": {}}

        full_teacher = None
        if args.eval_full:
            full_tag = f"{args.teacher_tag}_full" if args.teacher_tag else "full_default"
            full_teacher = build_full_teacher_scores(
                ds, "test", args.device, w1=args.teacher_w1, w2=args.teacher_w2,
                dist_tau=args.teacher_tau, dist_alpha=args.teacher_alpha,
                tag=full_tag)
            fq, flen, _ = full_teacher
            entry["full_teacher"] = frame_metric(
                ds, [q[: int(L)] for q, L in zip(fq, flen)], args)

        key = CFG[ds]["primary"]
        vals, full_vals = [], []
        for seed in args.seeds:
            model, info = train_one(ds, seed, args, scene, (Xtr, ytr, ltr, ttr), "full")
            scores = predict_scores(model, Xte, lte, args, scene, teacher=tte)
            metrics = frame_metric(ds, scores, args)
            vals.append(primary(metrics, ds))
            row = {"metrics": metrics, **info}
            if full_teacher is not None:
                deltas = predict_deltas(model, Xte, lte, args, scene, teacher=tte)
                fscores = full_resolution_scores(fq, flen, lte, deltas,
                                                 args.full_smooth)
                fmetrics = frame_metric(ds, fscores, args)
                full_vals.append(primary(fmetrics, ds))
                row["full_metrics"] = fmetrics
            entry["seeds"][str(seed)] = row
            if seed == args.seeds[0]:
                torch.save(
                    {"state": model.state_dict(), "scene": {
                        "mu": scene["mu"], "U": scene["U"]},
                     "args": vars(args)},
                    OUT / f"{Path(args.out_name).stem}_{ds}_seed{seed}.pt")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        entry["mean"] = round(float(np.mean(vals)), 4)
        entry["std"] = round(float(np.std(vals)), 4) if len(vals) > 1 else 0.0
        if full_vals:
            entry["full_mean"] = round(float(np.mean(full_vals)), 4)
            entry["full_std"] = round(float(np.std(full_vals)), 4) if len(full_vals) > 1 else 0.0

        for ab in args.ablate:
            if ab == "full":
                continue
            model, info = train_one(ds, args.seeds[0], args, scene,
                                    (Xtr, ytr, ltr, ttr), ab)
            scores = predict_scores(model, Xte, lte, args, scene, teacher=tte)
            metrics = frame_metric(ds, scores, args)
            row = {"metrics": metrics, **info}
            if full_teacher is not None:
                deltas = predict_deltas(model, Xte, lte, args, scene, teacher=tte)
                fscores = full_resolution_scores(fq, flen, lte, deltas,
                                                 args.full_smooth)
                row["full_metrics"] = frame_metric(ds, fscores, args)
            entry["ablations"][ab] = row
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if args.stress:
            entry["stress"] = {}
            model, _ = train_one(ds, args.seeds[0], args, scene,
                                 (Xtr, ytr, ltr, ttr), "full")
            v = torch.as_tensor(scene["U"][:, 0], dtype=torch.float32)
            v = v / v.norm()
            for alpha in (0.1, 0.2, 0.4):
                offset = v * (alpha * 5.0)
                scores = predict_scores(model, Xte, lte, args, scene, offset=offset, teacher=tte)
                entry["stress"][str(alpha)] = frame_metric(ds, scores, args)[key]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        entry["seconds"] = round(time.time() - t0, 1)
        report["results"][ds] = entry
        with open(OUT / args.out_name, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        extra = ""
        if full_vals:
            extra = (f"; full {entry['full_mean']:.4f} ± {entry['full_std']:.4f}")
        print(f"[{ds}] mean {key} {entry['mean']:.4f} ± {entry['std']:.4f}{extra}; "
              f"scene probe {probe}; seconds {entry['seconds']}", flush=True)

    print("DONE ->", OUT / args.out_name, flush=True)


if __name__ == "__main__":
    main()
