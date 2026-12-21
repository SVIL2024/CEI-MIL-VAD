"""Consolidate the teacher-swap experiment (VadCLIP vs DSANet teacher).

Reads the CEI-MIL result JSONs for both teachers and prints one table with the
teacher-only baseline (``no_event``), the full model, the ``no_cf`` ablation and
the two marginal gains, per seed and best-of-three. Writes
``results/teacher_swap_summary.json``.

Two JSON schemas exist in ``results/``: the older flat one
(``results[ds]["seeds"][seed]["ablations"]``) and the newer per-seed one
(``results[ds][seed]["ablations"]``). Both are handled.
"""

from __future__ import annotations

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

VADCLIP = {"ucf": ["cei_mil_ucf.json"], "xd": ["cei_mil_xd.json"]}
DSANET = {
    "ucf": ["cei_mil_dsanet_ucf.json", "cei_mil_dsanet_ucf_s12.json"],
    "xd": ["cei_mil_dsanet_xd.json", "cei_mil_dsanet_xd_s12.json"],
}
KEY = {"ucf": "auc1", "xd": "ap1"}


def _metric(block, key):
    try:
        return block["full_metrics"][key]
    except (KeyError, TypeError):
        return None


def _extract(node, key):
    """Return {seed: {full, no_event, no_cf, coverage}} from either schema."""
    out = {}
    seeds = node.get("seeds")
    if isinstance(seeds, dict) and all(str(k).isdigit() for k in seeds):
        # older flat schema: ablations nested per seed
        for seed, payload in seeds.items():
            abl = payload.get("ablations", {}) or {}
            out[str(seed)] = {
                "full": _metric(payload, key),
                "no_event": _metric(abl.get("no_event", {}), key),
                "no_cf": _metric(abl.get("no_cf", {}), key),
                "coverage": node.get("pseudo_event_coverage"),
            }
        return out
    for seed, payload in node.items():
        if not str(seed).isdigit():
            continue
        full = _metric((payload.get("seeds") or {}).get(seed, {}), key)
        abl = payload.get("ablations", {}) or {}
        out[str(seed)] = {
            "full": full,
            "no_event": _metric(abl.get("no_event", {}), key),
            "no_cf": _metric(abl.get("no_cf", {}), key),
            "coverage": payload.get("pseudo_event_coverage"),
        }
    return out


def collect(files, ds):
    seeds = {}
    for name in files:
        path = OUT / name
        if not path.exists():
            print(f"  [skip] {name} missing")
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        node = report.get("results", {}).get(ds)
        if node:
            seeds.update(_extract(node, KEY[ds]))
    return seeds


def main() -> int:
    summary = {ds: {"VadCLIP": collect(VADCLIP[ds], ds),
                    "DSANet": collect(DSANET[ds], ds)}
               for ds in ("ucf", "xd")}

    for ds in ("ucf", "xd"):
        metric = "AUC" if ds == "ucf" else "AP"
        print(f"\n=== {ds.upper()} ({metric}) ===")
        print(f"{'teacher':<9}{'seed':<6}{'teacher':>9}{'full':>9}"
              f"{'no_cf':>9}{'d_event':>9}{'d_causal':>10}{'cov':>7}")
        for teacher, seeds in summary[ds].items():
            for seed in sorted(seeds, key=int):
                s = seeds[seed]
                if s["no_event"] is None or s["full"] is None:
                    continue
                dc = f"{s['full'] - s['no_cf']:+.4f}" if s["no_cf"] else "   n/a"
                print(f"{teacher:<9}{seed:<6}{s['no_event']:>9.4f}"
                      f"{s['full']:>9.4f}"
                      f"{(s['no_cf'] if s['no_cf'] else float('nan')):>9.4f}"
                      f"{s['full'] - s['no_event']:>+9.4f}{dc:>10}"
                      f"{(s['coverage'] or 0):>7.4f}")
            vals = [v["full"] for v in seeds.values() if v["full"]]
            if vals:
                print(f"{teacher:<9}{'best':<6}{'':>9}{max(vals):>9.4f}")

    (OUT / "teacher_swap_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("\nwrote", OUT / "teacher_swap_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
