"""Teacher-side and full-resolution event-map inference study.

Trains the unchanged CEI-MIL model once per dataset, then compares inference
protocols without changing training:
  - current: interpolate the combined sampled residual;
  - fullmap: interpolate only the base residual and evaluate the anchored
    Gaussian event map directly at full resolution;
  - alternative/ensemble full teachers under both protocols.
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
from torch.utils.data import DataLoader

import cimil
import cei_mil
import supplemental_experiments as sup

OUT = PROJECT_ROOT / "results"
FEAT = PROJECT_ROOT / "features"


@torch.no_grad()
def get_components(model, X, lengths, args, scene, anchor, teacher):
    model.eval()
    mu = torch.as_tensor(scene["mu"], device=args.device, dtype=torch.float32)
    U = torch.as_tensor(scene["U"], device=args.device, dtype=torch.float32)
    amu = torch.as_tensor(anchor[0], device=args.device, dtype=torch.float32)
    asig = torch.as_tensor(anchor[1], device=args.device, dtype=torch.float32)
    ds = cimil.BagDataset(X, np.zeros(len(X)), lengths, teacher)
    loader = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False)
    flags = argparse.Namespace(use_residual=True, use_cf=False, use_grl=False,
                               use_group=False, use_temp=False,
                               teacher_input=True)
    base, evt, scale, alpha, cmu, csig = [], [], [], [], [], []
    for xb, _, lb, tb, bidx in loader:
        xb, tb = xb.to(args.device), tb.to(args.device)
        idx = bidx.to(args.device)
        xin = torch.cat([xb, tb.unsqueeze(-1)], dim=-1)
        out = model(xin, xb.mean(dim=1),
                    torch.zeros(len(xb), dtype=torch.long, device=args.device),
                    mu, U, amu[idx], asig[idx], flags, lengths=lb)
        ef = out["event_f"]
        sc = float(model.event_scale.detach().cpu())
        for i in range(len(xb)):
            L = int(lb[i])
            base.append(out["delta"][i, :L].cpu().numpy().astype(np.float32))
            evt.append((sc * ef["delta"][i, :L]).cpu().numpy().astype(np.float32))
            alpha.append(ef["alpha"][i].cpu().numpy().astype(np.float32))
            cmu.append(ef["mu"][i].cpu().numpy().astype(np.float32))
            csig.append(ef["sig"][i].cpu().numpy().astype(np.float32))
            scale.append(sc)
    return base, evt, alpha, cmu, csig, scale[0]


def full_event_map(alpha, mu, sig, L):
    pos = np.arange(int(L), dtype=np.float32) / max(1, int(L) - 1)
    smap = np.zeros(int(L), dtype=np.float32)
    for a, m, s in zip(alpha, mu, sig):
        smap += float(a) * np.exp(-0.5 * ((pos - float(m)) /
                                         max(float(s), 1e-3)) ** 2)
    return smap - smap.mean()


def add_deltas(q, deltas, L, smooth):
    q = np.asarray(q, dtype=np.float32)[:int(L)]
    z = np.log(np.clip(q, 1e-4, 1 - 1e-4) /
               (1 - np.clip(q, 1e-4, 1 - 1e-4)))
    e = np.zeros(int(L), dtype=np.float32)
    for d in deltas:
        d = np.asarray(d, dtype=np.float32)
        e = e + cimil.expand_residual(d, len(d), int(L))
    s = 1.0 / (1.0 + np.exp(-(z + e)))
    if smooth and int(smooth) > 1:
        k = np.ones(int(smooth), dtype=np.float32) / int(smooth)
        s = np.convolve(s, k, mode="same")
    return s.astype(np.float32)


def load_teacher(path, wanted_stems, lengths):
    z = np.load(path, allow_pickle=True)
    smap = {str(s): i for i, s in enumerate(z["stems"])}
    out = []
    for stem, L in zip(wanted_stems, lengths):
        i = smap[str(stem)]
        out.append(np.asarray(z["scores"][i], dtype=np.float32)[:int(L)])
    return out


def ensemble(a, b, w=0.25, eps=1e-6):
    out = []
    for sa, sb in zip(a, b):
        pa = np.clip(sa, eps, 1 - eps)
        pb = np.clip(sb, eps, 1 - eps)
        za = np.log(pa / (1 - pa))
        zb = np.log(pb / (1 - pb))
        out.append(1.0 / (1.0 + np.exp(-((1 - w) * za + w * zb))))
    return out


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
    ap.add_argument("--out-name", default="teacher_event_inference.json")
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.device = args.device if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / args.out_name
    if args.resume and path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        report["settings"] = vars(args)
    else:
        report = {"settings": vars(args), "results": {}}
    for seed in args.seeds:
        args.seed = seed
        for ds in args.datasets:
            t0 = time.time()
            print(f"\n===== {ds} seed {seed} teacher/event inference =====", flush=True)
            bundle = sup.prepare(ds, args)
            Xte, yte, lte = bundle["test_cache"]
            model = cei_mil.train_one(ds, seed, args, bundle["scene"],
                                      bundle["train_cache"],
                                      bundle["anchor_tr"], "full")
            base, evt, alpha, mu, sig, scale = get_components(
                model, Xte, lte, args, bundle["scene"], bundle["anchor_te"],
                bundle["test_teacher"])
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            primary = bundle["fq_s"]
            stems, lens = bundle["test_stems"], bundle["fl_s"]
            if ds == "ucf":
                alt = load_teacher(FEAT / "ucf_test_teacher_default_full.npz",
                                   stems, lens)
            else:
                alt = load_teacher(FEAT / "xd_test_teacher_cbs15_full.npz",
                                   stems, lens)
            ens = ensemble(primary, alt, 0.25)
            teachers = {"primary": primary, "alt": alt, "ensemble": ens}
            methods = {}
            for tname, tq in teachers.items():
                methods[f"current_{tname}"] = [
                    add_deltas(q, [np.asarray(b) + np.asarray(e)], L,
                               args.full_smooth)
                    for q, b, e, L in zip(tq, base, evt, lens)]
                methods[f"fullmap_{tname}"] = [
                    add_deltas(q, [b, scale * full_event_map(a, m, s, L)], L,
                               args.full_smooth)
                    for q, b, a, m, s, L in zip(tq, base, alpha, mu, sig, lens)]
            entry = {
                "seconds": round(time.time() - t0, 1),
                "event_scale": round(float(scale), 4),
                "metrics": {k: sup.exact_metrics(ds, v) for k, v in methods.items()},
                "event_metrics": sup.event_table(ds, methods, bundle["gt_videos"]),
            }
            report["results"].setdefault(ds, {})[str(seed)] = entry
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                            encoding="utf-8")
            for k, v in entry["metrics"].items():
                print(f"  {k}: {sup.primary(ds, v):.4f}", flush=True)
            print(f"  done in {entry['seconds']}s", flush=True)
    print("Wrote", path, flush=True)


if __name__ == "__main__":
    main()
