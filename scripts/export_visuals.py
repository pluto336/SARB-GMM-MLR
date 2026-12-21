"""Export prototype / GMM visualization data and demo sample images (run on the training server).

Usage:
  python scripts/export_visuals.py --ckpt outputs/gmmsc_p50/best.pth \
      --bank outputs/gmmsc_p50/best_bank.npz --gmm-details outputs/gmmsc_p50/best_gmm_details.npz \
      --out app/static/data/prototypes_viz.json --samples-dir app/static/data/samples
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.dataset import VOC2007MultiLabel, VOC_CLASSES, build_transforms, sample_partial_mask  # noqa: E402
from src.models import SARBModel  # noqa: E402
from src.prototypes import PrototypeBank  # noqa: E402


@torch.no_grad()
def collect_features(model, loader, labels_all, mask, device, feat_dim):
    model.eval()
    feats = [[] for _ in range(len(VOC_CLASSES))]
    labels_all = labels_all.numpy()
    mask = mask.numpy()
    for img, _, idx in loader:
        img = img.to(device)
        _, s, _ = model(img, return_aux=True)
        s = s.cpu().numpy()
        for b_i, si in enumerate(idx.numpy()):
            for c in range(len(VOC_CLASSES)):
                if mask[si, c] > 0.5 and labels_all[si, c] > 0.5:
                    feats[c].append(s[b_i, c])
    return [np.stack(f, 0) if f else np.zeros((0, feat_dim), dtype=np.float32) for f in feats]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.path.expanduser("~/ai_homework/data/VOCdevkit/VOC2007"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--gmm-details", default="")
    p.add_argument("--out", default=os.path.join(ROOT, "app", "static", "data", "prototypes_viz.json"))
    p.add_argument("--samples-dir", default=os.path.join(ROOT, "app", "static", "data", "samples"))
    p.add_argument("--num-points", type=int, default=320)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    margs = ckpt["args"]
    model = SARBModel(len(VOC_CLASSES), feat_dim=margs["feat_dim"], dropout=margs["dropout"],
                      pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    bank = PrototypeBank.load(args.bank)

    ds = VOC2007MultiLabel(args.data_root, "trainval", build_transforms(train=False))
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    prob = margs.get("prob", 0.5)
    mask = sample_partial_mask(ds.targets, prob, margs.get("seed", 42), 0)
    class_feats = collect_features(model, loader, ds.targets, mask, device, margs["feat_dim"])

    gmm_details = {}
    if args.gmm_details and os.path.exists(args.gmm_details):
        z = np.load(args.gmm_details)
        for k in z.files:
            gmm_details[k] = z[k]

    rng = np.random.RandomState(args.seed)
    classes, viz_list, stats = [], [], []
    for c, cls in enumerate(VOC_CLASSES):
        X = class_feats[c]
        if len(X) < 5:
            X = np.repeat(bank.means[c, :1], 5, 0)
        pca = PCA(n_components=2, random_state=args.seed)
        coords = pca.fit_transform(X)
        comp, mu = pca.components_, pca.mean_
        if len(coords) > args.num_points:
            sel = rng.choice(len(coords), args.num_points, replace=False)
            coords = coords[sel]

        k_eff = int(bank.eff_components[c])
        gmm_means = bank.means[c][:k_eff]
        m2 = (gmm_means - mu) @ comp.T
        cov_key = "cov_%d" % c
        covs2 = []
        if cov_key in gmm_details:
            covs = gmm_details[cov_key]
            for ki in range(len(covs)):
                cov2 = comp @ covs[ki] @ comp.T
                covs2.append(cov2.tolist())
        else:
            for ki in range(len(gmm_means)):
                covs2.append([[0.0, 0.0], [0.0, 0.0]])

        # KMeans centroids fitted on the very same features for visual comparison
        km_k = max(1, min(int(margs.get("proto_num", 3)), max(1, len(X) // 8)))
        if len(X) > 1 and km_k > 1:
            km = KMeans(n_clusters=km_k, n_init=10, random_state=args.seed).fit(X)
            km2 = ((km.cluster_centers_ - mu) @ comp.T).tolist()
        else:
            km2 = [((X.mean(0) - mu) @ comp.T).tolist()]

        classes.append(cls)
        viz_list.append({
            "points": coords.round(3).tolist(),
            "gmm_means": m2.round(3).tolist(),
            "gmm_covs": [[[round(float(v), 4) for v in row] for row in cov] for cov in covs2],
            "kmeans_means": [[round(float(v), 3) for v in m] for m in km2],
            "explained_var": pca.explained_variance_ratio_.round(4).tolist(),
        })
        stats.append({
            "class": cls,
            "n_samples": int(len(X)),
            "n_clusters_samples": int(bank.n_samples[c]),
            "eff_components": k_eff,
            "num_protos": int(margs.get("proto_num", 3)),
            "reg_covar": float(bank.reg_values.get(c, 0.0)),
            "mean_feature_var": float(X.var(axis=0).mean()) if len(X) > 1 else 0.0,
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"classes": classes, "viz": viz_list, "stats": stats,
                   "prob": prob, "proto_method": margs.get("proto_method")}, f)
    print("wrote", args.out)

    # ---- demo sample images from VOC2007 test ----
    test_root = os.path.join(args.data_root)
    list_file = os.path.join(test_root, "ImageSets", "Main", "test.txt")
    with open(list_file) as f:
        test_ids = [l.strip().split()[0] for l in f if l.strip()]
    test_ds = VOC2007MultiLabel(args.data_root, "test", build_transforms(train=False))
    targets = test_ds.targets.numpy()
    rel = os.path.join("..", "..", "outputs", "gmmsc_p50", "test_probs.npy")
    probs = np.load(os.path.join(ROOT, rel)) if os.path.exists(os.path.join(ROOT, rel)) else None
    # prefer images with 3-4 ground-truth labels (visually clear multi-label cases)
    order = np.argsort(-((targets.sum(1) == 3).astype(np.float32) * 1000 + targets.sum(1)))
    os.makedirs(args.samples_dir, exist_ok=True)
    manifest, chosen = [], []
    for i in order:
        nlab = int(targets[i].sum())
        if nlab < 2 or nlab > 4:
            continue
        if len(chosen) >= 4:
            break
        img_id = test_ids[i]
        src = os.path.join(args.data_root, "JPEGImages", img_id + ".jpg")
        dst = os.path.join(args.samples_dir, img_id + ".jpg")
        shutil.copyfile(src, dst)
        labels = [VOC_CLASSES[j] for j in np.where(targets[i] > 0)[0]]
        manifest.append({"file": img_id + ".jpg", "title": " / ".join(labels)})
        chosen.append(img_id)
    with open(os.path.join(args.samples_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("samples:", manifest)


if __name__ == "__main__":
    main()
