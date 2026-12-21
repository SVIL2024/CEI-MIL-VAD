"""Consolidate the three frozen-teacher profiles into one JSON.

Head choice follows each source's published metric: VadCLIP pipeline uses p1 on
UCF and p2 on XD; DSANet uses p1 on UCF and p2 on XD (its published XD AP comes
from the hierarchical head); REBA reports UCF 87.69 AUC / XD 84.29 AP from p1.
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

PROFILES = {
    "ucf": [
        ("vadclip_cbs15", "dsanet_teacher_probe.json", "ucf",
         "VadCLIP (current)", "p1"),
        ("dsanet", "dsanet_teacher_probe.json", "ucf", "DSANet p1", "p1"),
        ("reba", "reba_teacher_probe_ucf.json", "ucf", "REBA p1", "p1"),
    ],
    "xd": [
        ("vadclip_cbsms", "dsanet_teacher_probe.json", "xd",
         "VadCLIP (current)", "p2"),
        ("dsanet", "dsanet_teacher_probe.json", "xd", "DSANet p2", "p2"),
        ("reba", "reba_teacher_probe.json", "xd", "REBA p1", "p1"),
    ],
}

out = {}
for ds, rows in PROFILES.items():
    out[ds] = {}
    for tag, src, key_ds, name, head in rows:
        r = json.load(open(OUT / src))[key_ds][name]
        out[ds][tag] = {
            "head": head,
            "frame_auc": r["frame"]["auc"],
            "frame_ap": r["frame"]["ap"],
            "anchor_coverage": r["anchor"]["coverage"],
            "event_f1": r["event"]["event_f1"],
            "fragmentation_ratio": r["event"]["fragmentation_ratio"],
            "mean_matched_iou": r["event"]["mean_matched_iou"],
        }

dest = OUT / "teacher_profiles.json"
dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
