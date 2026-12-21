"""Summarize adaptive-GMM statistics from saved prototype banks (run on server or local).

Usage:
  python scripts/analyze_gmm.py --banks outputs/gmm_p10/best_bank.npz outputs/gmm_p50/best_bank.npz \
      --out results/gmm_analysis.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.dataset import VOC_CLASSES  # noqa: E402


def summarize(path):
    d = np.load(path, allow_pickle=True)
    means = d["means"]
    n_samples = d["n_samples"]
    eff = d["eff_components"]
    reg = d["reg_values"]
    feat_dim = means.shape[2]
    rows = []
    for c, cls in enumerate(VOC_CLASSES):
        rows.append({
            "class": cls,
            "n_known_positive": int(n_samples[c]),
            "n_lt_dim": bool(int(n_samples[c]) < feat_dim),
            "eff_components": int(eff[c]),
            "reg_covar": float(reg[c]),
        })
    summary = {
        "feat_dim": int(feat_dim),
        "num_classes": len(VOC_CLASSES),
        "classes": rows,
        "n_classes_lt_dim": int(np.sum(n_samples < feat_dim)),
        "n_classes_degraded": int(np.sum(eff < int(d["num_protos"]))),
        "n_classes_single": int(np.sum(eff == 1)),
        "min_samples": int(n_samples.min()),
        "max_samples": int(n_samples.max()),
        "min_reg": float(reg[reg > 0].min()) if np.any(reg > 0) else 0.0,
        "max_reg": float(reg.max()),
    }
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--banks", nargs="+", required=True)
    p.add_argument("--names", nargs="+", default=None)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "gmm_analysis.json"))
    args = p.parse_args()
    names = args.names or [os.path.basename(os.path.dirname(b)) for b in args.banks]
    out = {n: summarize(b) for n, b in zip(names, args.banks)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for k, v in out.items():
        print(k, "n<dim:", v["n_classes_lt_dim"], "degraded:", v["n_classes_degraded"],
              "single:", v["n_classes_single"], "samples:", v["min_samples"], "~", v["max_samples"],
              "reg:", v["min_reg"], "~", v["max_reg"])


if __name__ == "__main__":
    main()
