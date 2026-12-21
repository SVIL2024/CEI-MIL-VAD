"""Probe: can DSANet replace VadCLIP as the frozen teacher for CEI-MIL?

Cheap first step of the teacher-agnostic check. It does **not** train CEI-MIL.
It dumps DSANet frame scores into exactly the cache layout that
``cimil.build_full_teacher_scores`` produces, then reports the three quantities
that decide whether a teacher swap is worth a full retrain:

1. frame-level AUC (UCF) / AP (XD) of the teacher itself;
2. pseudo-event anchor coverage on the same balanced 800-video training subset
   used by CEI-MIL, with the same ``pseudo_events`` parameters;
3. event-level F1 / fragmentation / matched IoU on the test split, with the same
   prevalence-matched protocol as the paper.

The VadCLIP teacher is measured with the same functions from its existing
caches, so the two columns are directly comparable.

Two stages, deliberately separate processes: DSANet ships its own ``model``,
``utils`` and ``clip`` modules, and importing them in the same process as
``causal_vad`` (which pulls VadCLIP/GBC's ``utils``) makes module resolution
depend on import order. ``--stage score`` imports only DSANet,
``--stage probe`` imports only CEI-MIL.

Scoring mirrors ``src/ucf_test.py`` / ``src/xd_test.py``: chunk the CLIP
features with ``process_split``, run the model, combine the two heads with
``refine_scores_hierarchical`` at the dataset temperature (5.0 UCF, 1.0 XD).
``p1`` is the sigmoid of the MIL head, ``p2`` the hierarchical anomaly
probability; CEI-MIL uses p1 on UCF and p2 on XD.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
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

ROOT = VADCLIP_ROOT
OUT = PROJECT_ROOT / "results"
FEAT = PROJECT_ROOT / "features"
DSANET_SRC = PROJECT_ROOT / "third_party" / "DSANet-official" / "src"
CKPT_DIR = GBC_ROOT / "DSA-Net"

CFG = {
    "ucf": {
        "train_csv": "ucf_CLIP_rgb.csv",
        "test_csv": "ucf_CLIP_rgbtest.csv",
        "gt": "gt_ucf.npy",
        "primary": "p1",
        "temp": 5.0,
    },
    "xd": {
        "train_csv": "xd_CLIP_rgb.csv",
        "test_csv": "xd_CLIP_rgbtest.csv",
        "gt": "gt.npy",
        "primary": "p2",
        "temp": 1.0,
    },
}

UCF_PROMPTS = ["Normal", "Abuse", "Arrest", "Arson", "Assault", "Burglary",
               "Explosion", "Fighting", "RoadAccidents", "Robbery", "Shooting",
               "Shoplifting", "Stealing", "Vandalism"]
XD_PROMPTS = ["normal", "fighting", "shooting", "riot", "abuse",
              "car accident", "explosion"]


# --------------------------------------------------------------------------- #
# Small local copies of the CausalVAD helpers, so the score stage never imports
# causal_vad (which would put VadCLIP's `utils` ahead of DSANet's).
# --------------------------------------------------------------------------- #
def video_stem(path: str) -> str:
    return re.sub(r"__\d+\.npy$", "", Path(path).name)


def video_label(ds: str, label: str) -> int:
    if ds == "ucf":
        return 0 if label == "Normal" else 1
    return 0 if str(label).startswith("A") else 1


def balanced_video_stems(ds, df, n, seed=0):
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


def cache_path(ds: str, split: str) -> Path:
    return FEAT / f"{ds}_{split}_dsanet_full.npz"


# --------------------------------------------------------------------------- #
# Stage 1: score with DSANet
# --------------------------------------------------------------------------- #
def score_stage(ds: str, split: str, device, limit=None):
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(DSANET_SRC))
    from model import DSANet
    from utils.tools import get_batch_mask, process_split
    import ucf_option
    import xd_option

    def refine(logits_mlp, logits_align, temp):
        eps = 1e-12
        total_abnormal = torch.sigmoid(logits_mlp / temp)
        total_normal = 1.0 - total_abnormal
        p_align = F.softmax(logits_align / temp, dim=1)
        p_abn = p_align[:, 1:]
        p_abn = p_abn / (p_abn.sum(dim=1, keepdim=True) + eps)
        return torch.cat([total_normal, total_abnormal * p_abn], dim=1)

    opt = ucf_option if ds == "ucf" else xd_option
    args = opt.parser.parse_args([])
    args.model_path = str(CKPT_DIR / ("model_ucf.pth" if ds == "ucf"
                                      else "model_xd.pth"))
    prompt_text = UCF_PROMPTS if ds == "ucf" else XD_PROMPTS

    model = DSANet(args.classes_num, args.embed_dim, args.visual_length,
                   args.visual_width, args.visual_head, args.visual_layers,
                   args.attn_window, args.prompt_prefix, args.prompt_postfix,
                   args, device)
    state = torch.load(args.model_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"  [warn] missing={len(missing)} unexpected={len(unexpected)}",
              flush=True)
    model.to(device).eval()

    def probs(feat):
        feat = np.asarray(feat, dtype=np.float32)
        while feat.ndim > 2:
            feat = feat[0]
        chunks, clip_len = process_split(feat, args.visual_length)
        visual = torch.tensor(np.asarray(chunks, dtype=np.float32))
        if visual.ndim == 2:
            visual = visual.unsqueeze(0)
        visual = visual.to(device)

        maxlen, n = args.visual_length, int(clip_len)
        lengths = torch.zeros(int(n / maxlen) + 1)
        for j in range(int(n / maxlen) + 1):
            if j == 0 and n < maxlen:
                lengths[j] = n
            elif j == 0 and n > maxlen:
                lengths[j] = maxlen
                n -= maxlen
            elif n > maxlen:
                lengths[j] = maxlen
                n -= maxlen
            else:
                lengths[j] = n
        lengths = lengths.to(int)
        mask = get_batch_mask(lengths, maxlen).to(device)

        with torch.no_grad():
            out = model(visual, mask, prompt_text, lengths, args.DNP_use)
        logits1, logits2 = out[1], out[2]
        logits1 = logits1.reshape(-1, logits1.shape[-1])
        logits2 = logits2.reshape(-1, logits2.shape[-1])
        k = int(clip_len)
        combined = refine(logits1[:k], logits2[:k], args.temp)
        p1 = torch.sigmoid(logits1[:k].squeeze(-1))
        p2 = 1.0 - combined[:, 0]
        return (p1.cpu().numpy().astype(np.float32),
                p2.cpu().numpy().astype(np.float32))

    csv = CFG[ds]["train_csv" if split == "train" else "test_csv"]
    df = pd.read_csv(ROOT / "list" / csv)
    stems = df["path"].map(video_stem)

    p1s, p2s, lengths, kept = [], [], [], []
    t0 = time.time()
    if split == "test":
        rows = list(range(len(df)))
        if limit:
            rows = rows[:limit]
        for t, idx in enumerate(rows):
            a, b = probs(np.load(df.iloc[idx]["path"]))
            p1s.append(a)
            p2s.append(b)
            lengths.append(len(a))
            kept.append(stems.iloc[idx])
            if (t + 1) % 50 == 0:
                print(f"  {ds}/{split}: {t + 1}/{len(rows)} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    else:
        targets = balanced_video_stems(ds, df, 800, seed=0)
        if limit:
            targets = targets[:limit]
        keep = set(targets)
        for stem, g in df.groupby(stems, sort=True):
            if stem not in keep:
                continue
            a_parts, b_parts = [], []
            for idx in g.index.tolist():
                a, b = probs(np.load(df.iloc[idx]["path"]))
                a_parts.append(a)
                b_parts.append(b)
            a = np.concatenate(a_parts)
            b = np.concatenate(b_parts)
            p1s.append(a)
            p2s.append(b)
            lengths.append(len(a))
            kept.append(stem)
            if len(kept) % 50 == 0:
                print(f"  {ds}/{split}: {len(kept)}/{len(targets)} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    bundle = {
        "p1": p1s, "p2": p2s,
        "lengths": np.asarray(lengths, dtype=np.int64),
        "stems": np.asarray(kept, dtype=object),
    }
    print(f"[{ds}/{split}] scored {len(kept)} videos in "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    if limit:
        print("  (limit set: cache not written)", flush=True)
        return bundle
    np.savez_compressed(cache_path(ds, split),
                        p1=np.asarray(p1s, dtype=object),
                        p2=np.asarray(p2s, dtype=object),
                        lengths=bundle["lengths"], stems=bundle["stems"])
    print(f"  wrote {cache_path(ds, split)}", flush=True)
    return bundle


# --------------------------------------------------------------------------- #
# Stage 2: probe metrics, same code paths as the paper
# --------------------------------------------------------------------------- #
def load_cache(ds: str, split: str):
    z = np.load(cache_path(ds, split), allow_pickle=True)
    return {
        "p1": [np.asarray(x, dtype=np.float32) for x in z["p1"]],
        "p2": [np.asarray(x, dtype=np.float32) for x in z["p2"]],
        "lengths": z["lengths"],
        "stems": z["stems"],
    }


def probe_stage(ds: str, summary: dict):
    sys.path.insert(0, str(PROJECT_ROOT))
    import cimil
    import cei_mil
    from sklearn.metrics import average_precision_score, roc_auc_score
    from supplemental_experiments import event_metrics

    gt_all = np.load(ROOT / "list" / CFG[ds]["gt"])

    def frame_metrics(scores):
        flat = np.repeat(np.concatenate(scores), 16)
        n = min(len(flat), len(gt_all))
        return {
            "auc": round(float(roc_auc_score(gt_all[:n], flat[:n])), 4),
            "ap": round(float(average_precision_score(gt_all[:n], flat[:n])), 4),
        }

    def anchor_stats(scores, lengths, T=4096, smooth=5, n_events=4):
        sampled = np.stack([cimil.sample_scores(s, T) for s in scores])
        sampled = cimil.smooth_valid(sampled, lengths, smooth)
        mus, sigs, tgts, valid = cei_mil.pseudo_events(
            sampled, lengths, n_events=n_events, smooth=smooth)
        return {
            "coverage": round(float(valid.mean()), 4),
            "videos_with_all_anchors": round(
                float((valid.sum(axis=1) == n_events).mean()), 4),
            "mean_intensity": round(float(tgts[valid > 0].mean()), 4),
            "mean_width": round(float(sigs[valid > 0].mean()), 4),
        }

    def event_stats(scores, lengths, smooth=5):
        offs = np.concatenate(
            [[0], np.cumsum(np.asarray(lengths) * 16)]).astype(np.int64)
        gt_videos = [(gt_all[offs[i]:offs[i + 1]] > 0.5).astype(np.uint8)
                     for i in range(len(lengths))]
        s = scores
        if smooth and smooth > 1:
            k = np.ones(int(smooth), dtype=np.float32) / int(smooth)
            s = [np.convolve(np.asarray(x, dtype=np.float32), k, mode="same")
                 for x in scores]
        m = event_metrics(ds, s, gt_videos, "prevalence", 0.5)
        return {k2: m[k2] for k2 in ("event_precision", "event_recall",
                                     "event_f1", "fragmentation_ratio",
                                     "mean_matched_iou")}

    def train_counts(stems):
        want = set(str(x) for x in stems)
        df = pd.read_csv(ROOT / "list" / CFG[ds]["train_csv"])
        key = df["path"].map(video_stem)
        out = {}
        for stem, g in df.groupby(key, sort=True):
            if stem not in want:
                continue
            out[stem] = sum(int(np.load(p, mmap_mode="r").shape[0])
                            for p in g["path"])
        return out

    te = load_cache(ds, "test")
    tr = load_cache(ds, "train")
    key = CFG[ds]["primary"]
    other = "p2" if key == "p1" else "p1"

    rows = {}
    for name, k in ((f"DSANet {key}", key), (f"DSANet {other}", other)):
        rows[name] = {
            "key": k,
            "frame": frame_metrics(te[k]),
            "anchor": anchor_stats(tr[k], tr["lengths"]),
            "event": event_stats(te[k], te["lengths"]),
        }

    tag = "cbs15" if ds == "ucf" else "cbsms"
    vz = np.load(FEAT / f"{ds}_test_teacher_{tag}_full.npz", allow_pickle=True)
    v_scores = [np.asarray(s, dtype=np.float32)[:int(L)]
                for s, L in zip(vz["scores"], vz["lengths"])]
    vtz = np.load(FEAT / f"{ds}_train_teacher_T4096_{tag}_N800.npz",
                  allow_pickle=True)
    v_tr = [np.asarray(s, dtype=np.float32) for s in vtz["scores"]]
    counts = train_counts(vtz["stems"])
    v_trlen = np.asarray([counts[str(s)] for s in vtz["stems"]], dtype=np.int64)

    rows["VadCLIP (current)"] = {
        "key": key,
        "frame": frame_metrics(v_scores),
        "anchor": anchor_stats(v_tr, v_trlen),
        "event": event_stats(v_scores, vz["lengths"]),
    }

    print(f"\n=== {ds.upper()} (pipeline key: {key}) ===", flush=True)
    print(f"{'teacher':<18}{'key':<5}{'AUC':>7}{'AP':>7}{'cov':>7}"
          f"{'F1':>7}{'frag':>7}{'mIoU':>7}")
    for name, r in rows.items():
        print(f"{name:<18}{r['key']:<5}{r['frame']['auc']:>7.4f}"
              f"{r['frame']['ap']:>7.4f}{r['anchor']['coverage']:>7.4f}"
              f"{r['event']['event_f1']:>7.4f}"
              f"{r['event']['fragmentation_ratio']:>7.4f}"
              f"{r['event']['mean_matched_iou']:>7.4f}")
    summary[ds] = rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["score", "probe"], required=True)
    ap.add_argument("--datasets", nargs="+", default=["ucf", "xd"])
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-name", default="dsanet_teacher_probe.json")
    args = ap.parse_args()

    if args.stage == "score":
        import torch
        device = args.device if torch.cuda.is_available() else "cpu"
        print(f"device={device}", flush=True)
        for ds in args.datasets:
            for split in args.splits:
                score_stage(ds, split, device, limit=args.limit)
        return 0

    summary = {}
    for ds in args.datasets:
        probe_stage(ds, summary)
    out = OUT / args.out_name
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
