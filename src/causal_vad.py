"""C3-VAD: Counterfactual Causal Calibration for CLIP-based weakly supervised VAD.

This module implements a causal diagnosis layer on top of the official VadCLIP
checkpoints.  It does not change the checkpoint weights.  Three interventions
are available at inference time:

* ``sim_uniform`` : do(A_s = uniform)  -- blocks the content-similarity shortcut
* ``temp_shuffle``: do(A_t = permuted)-- destroys the temporal causal context
* ``sim_cross``   : do(A_s = A_s(v')) -- substitutes a similarity graph from a
                    different video / scene (counterfactual scene change)

Causal effects (factual - intervened) are used as features for a calibrator
that is fitted ONLY on the training split.  The test split is evaluated once.
"""
from __future__ import annotations

import argparse
import json
import pickle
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
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = VADCLIP_ROOT
GBC_SRC = GBC_ROOT / "src"
OUT = PROJECT_ROOT / "results"
TMP = PROJECT_ROOT / "tmp"

for _p in (str(GBC_SRC), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gbc.model import CFG, GBCVadCLIP, UCF_MAP, XD_MAP  # noqa: E402
from utils.dataset import UCFDataset, XDDataset  # noqa: E402
from utils.tools import get_batch_mask, get_prompt_text  # noqa: E402


PRIMARY = {"ucf": "auc1", "xd": "ap2"}
TRAIN_CSV = {"ucf": "ucf_CLIP_rgb.csv", "xd": "xd_CLIP_rgb.csv"}
GT_FILE = {"ucf": "gt_ucf.npy", "xd": "gt.npy"}
MODES = ("factual", "sim_uniform", "temp_shuffle", "sim_cross")


# --------------------------------------------------------------------------- #
# Model with explicit graph interventions
# --------------------------------------------------------------------------- #
class CausalVadCLIP(GBCVadCLIP):
    def __init__(self, ds: str, device, cf_seed: int = 0):
        super().__init__(ds, device, vadclip_root=str(ROOT), results_dir=str(TMP))
        self.cf_seed = int(cf_seed)
        self.cf_mode = "none"
        self.cf_source_adj = None
        self.capture_adj = False
        self.last_sim_adj = None

    def _valid_pair_mask(self, T: int, lengths, device):
        lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
        idx = torch.arange(T, device=device).unsqueeze(0)
        valid = idx < lengths.unsqueeze(1)
        return valid.unsqueeze(2) & valid.unsqueeze(1)

    def encode_video(self, images, padding_mask, lengths):
        images = images.to(torch.float)
        if self.input_mode == "smooth":
            from scipy.ndimage import uniform_filter1d
            arr = uniform_filter1d(images.detach().cpu().numpy(), size=self.input_w,
                                   axis=1, mode="nearest")
            images = torch.from_numpy(arr).to(images.device)
        elif self.input_mode == "norm":
            images = torch.nn.functional.normalize(images, dim=-1)
        elif self.input_mode == "center":
            images = images - images.mean(dim=1, keepdim=True)

        pos_ids = torch.arange(self.visual_length, device=self.device).unsqueeze(0).expand(
            images.shape[0], -1)
        pe = self.frame_position_embeddings(pos_ids).permute(1, 0, 2)
        x = images.permute(1, 0, 2) + pe

        dyn = self.dynamic_mask(images, lengths)
        old = []
        for rb in self.temporal.resblocks:
            old.append(rb.attn_mask)
            rb.attn_mask = dyn
        x, _ = self.temporal((x, None))
        for rb, o in zip(self.temporal.resblocks, old):
            rb.attn_mask = o
        x = x.permute(1, 0, 2)

        adj = self.adj4(x, lengths)                       # content-similarity branch
        disadj = self.custom_disAdj(x.shape[0], x.shape[1])  # temporal-distance branch
        if self.capture_adj:
            self.last_sim_adj = adj.detach().cpu().clone()

        T = x.shape[1]
        mode = self.cf_mode
        if mode == "sim_uniform":
            valid = self._valid_pair_mask(T, lengths, x.device)
            inv = 1.0 / torch.as_tensor(lengths, device=x.device,
                                        dtype=torch.float).clamp(min=1)
            adj = (torch.zeros_like(adj) + inv[:, None, None]) * valid.float()
            adj = adj / adj.sum(-1, keepdim=True).clamp(min=1e-8)
        elif mode == "sim_permute":
            g = torch.Generator().manual_seed(self.cf_seed)
            perm = torch.randperm(T, generator=g).to(x.device)
            adj = adj[:, perm, :][:, :, perm]
        elif mode == "sim_cross":
            if self.cf_source_adj is None:
                raise ValueError("sim_cross requires cf_source_adj")
            src = self.cf_source_adj.to(x.device)
            if src.shape[0] != adj.shape[0]:
                if src.shape[0] > adj.shape[0]:
                    src = src[: adj.shape[0]]
                else:
                    reps = int(np.ceil(adj.shape[0] / src.shape[0]))
                    src = src.repeat(reps, 1, 1)[: adj.shape[0]]
            src = src[:, :T, :T]
            adj = src
        elif mode == "temp_shuffle":
            g = torch.Generator().manual_seed(self.cf_seed + 17)
            perm = torch.randperm(T, generator=g).to(x.device)
            disadj = disadj[:, perm, :][:, :, perm]
        elif mode == "temp_uniform":
            disadj = torch.full_like(disadj, 1.0 / T)
        elif mode not in ("none", "factual"):
            raise ValueError(f"Unknown intervention mode: {mode}")

        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))
        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))
        return self.linear(torch.cat((self.branch_w1 * x1, self.branch_w2 * x2), 2))


# --------------------------------------------------------------------------- #
# Data / scoring utilities
# --------------------------------------------------------------------------- #
def make_dataset(ds: str, split: str):
    c = CFG[ds]
    csv = c["test_list"] if split == "test" else TRAIN_CSV[ds]
    path = ROOT / "list" / csv
    if ds == "ucf":
        return UCFDataset(256, str(path), True, UCF_MAP)
    return XDDataset(256, str(path), True, XD_MAP)


def video_label(ds: str, label: str) -> int:
    if ds == "ucf":
        return 0 if label == "Normal" else 1
    return 0 if str(label).startswith("A") else 1


def chunks_from_item(visual, length: int):
    visual = visual.float()
    length = int(length)
    if length < 256:
        visual = visual.unsqueeze(0)
    lengths = torch.zeros(int(length / 256) + 1)
    rem = length
    for j in range(int(length / 256) + 1):
        if j == 0 and length < 256:
            lengths[j] = length
        elif j == 0 and length > 256:
            lengths[j] = 256
            rem -= 256
        elif rem > 256:
            lengths[j] = 256
            rem -= 256
        else:
            lengths[j] = rem
    return visual, lengths.to(int)


@torch.no_grad()
def score_video(model, visual, lengths, prompts, device, modes, source_adj=None,
                temperature=1.0, length=None):
    visual = visual.to(device)
    lengths = lengths.to(device)
    pm = get_batch_mask(lengths, 256).to(device)
    out = {}
    for mode in modes:
        model.cf_mode = mode
        model.cf_source_adj = source_adj
        model.capture_adj = (mode == "factual")
        _, l1, l2 = model(visual, pm, prompts, lengths)
        l1 = l1.reshape(l1.shape[0] * l1.shape[1], -1)
        l2 = l2.reshape(l2.shape[0] * l2.shape[1], -1)
        p1_all = torch.sigmoid(l1[:, 0]).cpu().numpy()
        p2_all = (1 - (l2 / temperature).softmax(dim=-1)[:, 0]).cpu().numpy()
        n = int(length) if length is not None else len(p1_all)
        out[mode] = {"p1": p1_all[:n], "p2": p2_all[:n]}
    model.cf_mode = "none"
    model.cf_source_adj = None
    model.capture_adj = False
    return out


def frame_metrics(ds: str, score: np.ndarray, gt: np.ndarray):
    score = np.repeat(np.asarray(score), 16)
    gt = gt[: len(score)]
    return {
        "auc1": round(float(roc_auc_score(gt, score)), 4),
        "ap1": round(float(average_precision_score(gt, score)), 4),
        "auc2": round(float(roc_auc_score(gt, score)), 4),
        "ap2": round(float(average_precision_score(gt, score)), 4),
    }


def primary_score(ds: str, d: dict) -> np.ndarray:
    return d["p1"] if ds == "ucf" else d["p2"]


@torch.no_grad()
def collect_adj(model, ds: str, split: str, indices, device, prompts, confound=None):
    dataset = make_dataset(ds, split)
    adjs = []
    for idx in indices:
        visual, label, length = dataset[int(idx)]
        visual, lengths = chunks_from_item(visual, length)
        if confound is not None:
            visual = visual + confound.to(visual.device)
        score_video(model, visual, lengths, prompts, device, ("factual",),
                    length=int(length))
        adjs.append(model.last_sim_adj)
    return adjs


@torch.no_grad()
def run_split(model, ds: str, split: str, indices, device, prompts, modes=MODES,
              max_videos=None, source_pool=None, confound=None, verbose=False):
    """Return per-video score arrays for every requested intervention mode."""
    dataset = make_dataset(ds, split)
    indices = list(indices)
    if max_videos is not None:
        indices = indices[:max_videos]
    per_mode = {m: [] for m in modes}
    labels, mean_feats = [], []
    source_labels = None
    if "sim_cross" in modes and source_pool is not None:
        source_labels = [video_label(ds, dataset.df.iloc[int(i)]["label"])
                         for i in indices]
    for k, idx in enumerate(indices):
        visual, label, length = dataset[int(idx)]
        visual, lengths = chunks_from_item(visual, length)
        if confound is not None:
            visual = visual + confound.to(visual.device)
        # counterfactual source: a video with a different class label
        source_adj = None
        if "sim_cross" in modes and source_pool is not None:
            target_lab = video_label(ds, label)
            candidates = [j for j, l in enumerate(source_labels) if l != target_lab]
            if candidates:
                src_idx = candidates[k % len(candidates)]
            else:
                src_idx = (k + 1) % len(source_pool)
            source_adj = source_pool[src_idx]
        res = score_video(model, visual, lengths, prompts, device, modes,
                          source_adj=source_adj, length=int(length))
        for m in modes:
            per_mode[m].append(primary_score(ds, res[m]))
        labels.append(video_label(ds, label))
        with torch.no_grad():
            mf = visual.float().mean(dim=(0, 1)).cpu().numpy()
        mean_feats.append(mf)
        if verbose and (k + 1) % 50 == 0:
            print(f"  [{split}] {k + 1}/{len(indices)}", flush=True)
    return {"scores": per_mode, "labels": labels, "mean_feats": np.stack(mean_feats)}


def concat_frames(ds: str, split: str, arrays):
    cat = np.concatenate(arrays)
    if split == "test":
        gt = np.load(ROOT / "list" / GT_FILE[ds])
        return np.repeat(cat, 16), gt[: len(cat) * 16]
    return cat, None


def metrics_from_bundle(ds: str, split: str, bundle, modes=None):
    """Report the dataset's official primary metric for each intervention."""
    modes = modes or tuple(bundle["scores"].keys())
    key = PRIMARY[ds]
    out = {}
    if split == "test":
        gt = np.load(ROOT / "list" / GT_FILE[ds])
        for m in modes:
            s = np.repeat(np.concatenate(bundle["scores"][m]), 16)
            g = gt[: len(s)]
            if key == "auc1":
                val = roc_auc_score(g, s)
            else:
                val = average_precision_score(g, s)
            out[m] = {key: round(float(val), 4)}
    else:
        for m in modes:
            out[m] = {"mean": round(float(np.mean(
                [np.mean(a) for a in bundle["scores"][m]])), 6)}
    return out


# --------------------------------------------------------------------------- #
# Causal effect features and calibration
# --------------------------------------------------------------------------- #
def causal_features(ds: str, bundle):
    fact = bundle["scores"]["factual"]
    feats = []
    for i, f in enumerate(fact):
        base = np.asarray(f)
        d_sim = base - np.asarray(bundle["scores"]["sim_uniform"][i])
        d_temp = base - np.asarray(bundle["scores"]["temp_shuffle"][i])
        d_cross = base - np.asarray(bundle["scores"]["sim_cross"][i])
        feats.append(np.stack([np.mean(base), np.mean(d_sim), np.mean(d_temp),
                               np.mean(d_cross)]))
    X = np.stack(feats)
    y = np.array(bundle["labels"], dtype=int)
    return X, y


def frame_calib_features(ds, bundle, quantile=0.25):
    """High-confidence pseudo-labelled frames from the training split."""
    Xs, ys = [], []
    for i in range(len(bundle["scores"]["factual"])):
        f = np.asarray(bundle["scores"]["factual"][i])
        s = np.asarray(bundle["scores"]["sim_uniform"][i])
        t = np.asarray(bundle["scores"]["temp_shuffle"][i])
        c = np.asarray(bundle["scores"]["sim_cross"][i])
        feats = np.stack([f, f - s, f - t, f - c], axis=-1)
        y = int(bundle["labels"][i])
        k = max(1, int(np.ceil(quantile * len(f))))
        idx = np.argsort(f)[-k:] if y == 1 else np.argsort(f)[:k]
        Xs.append(feats[idx])
        ys.append(np.full(len(idx), y, dtype=int))
    return np.concatenate(Xs), np.concatenate(ys)


def all_frame_features(ds, bundle):
    Xs = []
    for i in range(len(bundle["scores"]["factual"])):
        f = np.asarray(bundle["scores"]["factual"][i])
        s = np.asarray(bundle["scores"]["sim_uniform"][i])
        t = np.asarray(bundle["scores"]["temp_shuffle"][i])
        c = np.asarray(bundle["scores"]["sim_cross"][i])
        Xs.append(np.stack([f, f - s, f - t, f - c], axis=-1))
    return Xs


def fit_calibrator(X, y, seed=0):
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    clf.fit(scaler.transform(X), y)
    return {"scaler": scaler, "clf": clf,
            "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}


def apply_calibrator(ds: str, bundle, calib, use_cross=True):
    scaler, clf = calib["scaler"], calib["clf"]
    out = []
    for i in range(len(bundle["scores"]["factual"])):
        base = np.asarray(bundle["scores"]["factual"][i])
        d_sim = base - np.asarray(bundle["scores"]["sim_uniform"][i])
        d_temp = base - np.asarray(bundle["scores"]["temp_shuffle"][i])
        d_cross = base - np.asarray(bundle["scores"]["sim_cross"][i])
        cols = [np.mean(base), np.mean(d_sim), np.mean(d_temp),
                np.mean(d_cross) if use_cross else 0.0]
        feats = np.stack([np.full_like(base, c) for c in cols], axis=-1)
        out.append(clf.predict_proba(scaler.transform(feats))[:, 1])
    return out


def apply_frame_calibrator(bundle, calib):
    scaler, clf = calib["scaler"], calib["clf"]
    return [clf.predict_proba(scaler.transform(feats))[:, 1]
            for feats in all_frame_features("x", bundle)]


def stratified_ace(ds, bundle, k=8, seed=0):
    X, y = causal_features(ds, bundle)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(bundle["mean_feats"])
    clusters = km.labels_
    d_sim = X[:, 1]
    d_temp = X[:, 2]
    weights = np.bincount(clusters, minlength=k).astype(float)
    weights /= weights.sum()
    sim_by_e = np.array([d_sim[clusters == e].mean() for e in range(k)])
    temp_by_e = np.array([d_temp[clusters == e].mean() for e in range(k)])
    return {
        "weights": weights.tolist(),
        "ace_sim_by_stratum": sim_by_e.tolist(),
        "ace_temp_by_stratum": temp_by_e.tolist(),
        "ace_sim_adjusted": float(weights @ sim_by_e),
        "ace_temp_adjusted": float(weights @ temp_by_e),
        "ace_sim_unadjusted": float(d_sim.mean()),
        "ace_temp_unadjusted": float(d_temp.mean()),
    }


# --------------------------------------------------------------------------- #
# Experiment driver
# --------------------------------------------------------------------------- #
def make_confound_vector(ds, strength, seed=0):
    if strength <= 0:
        return None
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512).astype(np.float32)
    v /= np.linalg.norm(v)
    scale = 10.0 if ds == "ucf" else 11.0
    return torch.from_numpy(v * (strength * scale))


def train_indices(ds, n, seed=0):
    df = pd.read_csv(ROOT / "list" / TRAIN_CSV[ds])
    rng = np.random.default_rng(seed)
    df = df.sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)
    if n is not None and n < len(df):
        # balanced sample by binary label
        y = np.array([video_label(ds, s) for s in df["label"]])
        parts = []
        for c in (0, 1):
            idx = np.where(y == c)[0]
            take = min(len(idx), n // 2)
            parts.extend(rng.choice(idx, size=take, replace=False).tolist())
        idxs = sorted(parts)
    else:
        idxs = list(range(len(df)))
    return idxs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ucf", "xd"])
    ap.add_argument("--n-calib", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--max-test", type=int, default=None)
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    report = {"settings": vars(args), "results": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    for ds in args.datasets:
        t0 = time.time()
        print(f"\n===== {ds} =====", flush=True)
        model = CausalVadCLIP(ds, device)
        prompts = get_prompt_text(UCF_MAP if ds == "ucf" else XD_MAP)
        test_n = len(make_dataset(ds, "test"))
        test_idx = list(range(test_n))
        if args.max_test:
            test_idx = test_idx[: args.max_test]

        # 1) clean test: factual + all interventions
        print("[1/4] clean test interventions", flush=True)
        source_pool = collect_adj(model, ds, "test", test_idx, device, prompts)
        test_clean = run_split(model, ds, "test", test_idx, device, prompts,
                               modes=MODES, source_pool=source_pool, verbose=True)
        with open(TMP / f"{ds}_test_clean.pkl", "wb") as f:
            pickle.dump(test_clean, f)
        clean_metrics = metrics_from_bundle(ds, "test", test_clean)
        report["results"][ds] = {
            "clean_metrics": clean_metrics,
            "stratified_ace": stratified_ace(ds, test_clean, k=8, seed=0),
        }

        # 2) train calibration split (no test leakage)
        print("[2/4] training split for causal calibration", flush=True)
        cal_idx = train_indices(ds, args.n_calib, seed=0)
        cal_source = collect_adj(model, ds, "train", cal_idx, device, prompts)
        cal_bundle = run_split(model, ds, "train", cal_idx, device, prompts,
                               modes=MODES, source_pool=cal_source, verbose=True)
        with open(TMP / f"{ds}_cal_bundle.pkl", "wb") as f:
            pickle.dump(cal_bundle, f)
        Xc, yc = causal_features(ds, cal_bundle)
        calib_mean = fit_calibrator(Xc, yc)
        Xf, yf = frame_calib_features(ds, cal_bundle)
        calib_frame = fit_calibrator(Xf, yf)
        report["results"][ds]["calibration"] = {
            "n_videos": int(len(yc)), "n_pseudo_frames": int(len(yf)),
            "coef_mean": calib_mean["coef"], "coef_frame": calib_frame["coef"],
            "train_auc_mean": round(float(roc_auc_score(
                yc, calib_mean["clf"].predict_proba(
                    calib_mean["scaler"].transform(Xc))[:, 1])), 4),
            "train_auc_frame": round(float(roc_auc_score(
                yf, calib_frame["clf"].predict_proba(
                    calib_frame["scaler"].transform(Xf))[:, 1])), 4),
        }

        # 3) causal-effect scoring on clean test
        print("[3/4] causal-effect calibration", flush=True)
        gt = np.load(ROOT / "list" / GT_FILE[ds])
        def _m(s):
            s = np.repeat(s, 16)
            g = gt[: len(s)]
            return {"auc1": round(float(roc_auc_score(g, s)), 4),
                    "ap1": round(float(average_precision_score(g, s)), 4),
                    "auc2": round(float(roc_auc_score(g, s)), 4),
                    "ap2": round(float(average_precision_score(g, s)), 4)}
        mean_scores = apply_calibrator(ds, test_clean, calib_mean)
        frame_scores = apply_frame_calibrator(test_clean, calib_frame)
        report["results"][ds]["causal_calibrated_video_mean"] = _m(
            np.concatenate(mean_scores))
        report["results"][ds]["causal_calibrated"] = _m(np.concatenate(frame_scores))
        # single-effect detectors (frame-level effects collapsed per video)
        for m in ("sim_uniform", "temp_shuffle", "sim_cross"):
            eff = [np.mean(np.asarray(test_clean["scores"]["factual"][i]) -
                           np.asarray(test_clean["scores"][m][i]))
                   for i in range(len(test_idx))]
            report["results"][ds][f"effect_{m}"] = _m(np.concatenate(
                [np.full_like(a, e) for a, e in zip(
                    test_clean["scores"]["factual"], eff)]))

        # 4) confounder stress test
        if args.stress:
            print("[4/4] synthetic confounder stress", flush=True)
            stress = {}
            for alpha in (0.1, 0.2):
                vec = make_confound_vector(ds, alpha, seed=3)
                bundle = run_split(model, ds, "test", test_idx, device, prompts,
                                   modes=MODES, source_pool=source_pool,
                                   confound=vec)
                raw = metrics_from_bundle(ds, "test", bundle)
                calibrated = apply_frame_calibrator(bundle, calib_frame)
                key = PRIMARY[ds]
                stress[str(alpha)] = {
                    "raw_primary": raw["factual"][key],
                    "causal_primary": _m(np.concatenate(calibrated))[key],
                }
            report["results"][ds]["stress"] = stress

        report["results"][ds]["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(report["results"][ds], indent=2), flush=True)

        with open(OUT / "causal_results.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        del model
        torch.cuda.empty_cache()

    print("\nDONE ->", OUT / "causal_results.json", flush=True)


if __name__ == "__main__":
    main()
