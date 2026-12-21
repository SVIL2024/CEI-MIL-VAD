"""Consolidate the three-teacher CEI-MIL study into one results JSON.

Teachers: VadCLIP (cbs15/cbsms, the paper protocol), DSANet, REBA. For each
dataset and teacher this records the teacher's own profile, the CEI-MIL
best-of-three-seed metrics, and the per-seed ablation deltas. The REBA runs use
the p1 head on both datasets (its published numbers); DSANet keeps p2 on XD.
"""
import json
from pathlib import Path

import os

PROJECT_ROOT = Path(os.environ.get(
    "CEIMIL_ROOT", str(Path(__file__).resolve().parents[1])))
VADCLIP_ROOT = Path(os.environ.get(
    "VADCLIP_ROOT", str(PROJECT_ROOT / "third_party" / "VadCLIP-main")))
GBC_ROOT = Path(os.environ.get(
    "GBC_ROOT", str(PROJECT_ROOT / "third_party" / "GBC-VAD")))

OUT = PROJECT_ROOT / "results"

profiles = json.load(open(OUT / "teacher_profiles.json"))

# CEI-MIL results per teacher: [(result_file, results_key, metric)].
# DSANet seed-0 and seed-1/2 runs live in separate files and are merged here.
RUNS = {
    "ucf": {
        "vadclip_cbs15": [("cei_mil_ucf.json", "ucf", "auc1")],
        "dsanet": [("cei_mil_dsanet_ucf.json", "ucf", "auc1"),
                   ("cei_mil_dsanet_ucf_s12.json", "ucf", "auc1")],
        "reba": [("cei_mil_reba_ucf.json", "ucf", "auc1")],
    },
    "xd": {
        "vadclip_cbsms": [("cei_mil_xd.json", "xd", "ap1")],
        "dsanet": [("cei_mil_dsanet_xd.json", "xd", "ap1"),
                   ("cei_mil_dsanet_xd_s12.json", "xd", "ap1")],
        "reba": [("cei_mil_reba_xd.json", "xd", "ap1")],
    },
}


def seed_node(node):
    """Return {seed: payload} whether the file stores seeds dict or seed keys."""
    return node["seeds"]


out = {}
for ds, teachers in RUNS.items():
    out[ds] = {}
    for tag, entries in teachers.items():
        metric = entries[0][2]
        rows = {}
        for fname, key, metric in entries:
            node = json.load(open(OUT / fname))["results"][key]
            if "seeds" in node:
                # Old writer: {method, seeds:{s:{full_metrics, ablations}},
                #              ablations:{...}, best_full, ...}
                for s, p in node["seeds"].items():
                    abl = p.get("ablations") or node.get("ablations", {})
                    rows[s] = (p["full_metrics"][metric],
                               abl["no_event"]["full_metrics"][metric],
                               abl["no_cf"]["full_metrics"][metric])
            else:
                # New writer: {s: {seeds:{s:{full_metrics}},
                #                  ablations:{...}, ...}}
                for s, v in node.items():
                    if not isinstance(v, dict) or "seeds" not in v:
                        continue
                    abl = v.get("ablations", {})
                    p = next(iter(v["seeds"].values()))
                    rows[s] = (p["full_metrics"][metric],
                               abl["no_event"]["full_metrics"][metric],
                               abl["no_cf"]["full_metrics"][metric])
        out_rows = {}
        for seed, (full, ne, nc) in rows.items():
            out_rows[seed] = {
                "full": round(float(full), 4),
                "no_event": round(float(ne), 4),
                "no_cf": round(float(nc), 4),
                "d_event": round(float(full - ne), 4),
                "d_causal": round(float(full - nc), 4),
            }
        best = max(out_rows, key=lambda s: out_rows[s]["full"])
        out[ds][tag] = {
            "teacher_profile": profiles[ds][tag],
            "metric": metric,
            "best_seed": best,
            "best_full": out_rows[best]["full"],
            "seeds": out_rows,
        }

dest = OUT / "teacher_swap_full.json"
dest.write_text(json.dumps(out, indent=2), encoding="utf-8")

for ds in out:
    print(f"=== {ds.upper()} ===")
    for tag, v in out[ds].items():
        tp = v["teacher_profile"]
        de = [rows["d_event"] for rows in v["seeds"].values()]
        dc = [rows["d_causal"] for rows in v["seeds"].values()]
        print(f"{tag:<14} teacher {tp['frame_auc']:.4f}/{tp['frame_ap']:.4f} "
              f"F1 {tp['event_f1']:.4f} cov {tp['anchor_coverage']:.4f} | "
              f"best {v['best_full']:.4f} (seed {v['best_seed']}) | "
              f"d_event {min(de):+.4f}..{max(de):+.4f} "
              f"d_causal {min(dc):+.4f}..{max(dc):+.4f}")
print("wrote", dest)
