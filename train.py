import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import VOC2007MultiLabel, build_transforms, sample_partial_mask, VOC_CLASSES
from src.losses import partial_bce, ilrb_loss, plrb_loss, partial_supcon_loss
from src.metrics import compute_metrics
from src.models import SARBModel
from src.prototypes import PrototypeBank
from src.utils import set_seed, ensure_dir, save_json, append_jsonl, AverageMeter


def parse_args():
    p = argparse.ArgumentParser(description="SARB-lite with GMM prototypes and Partial SupCon on VOC2007")
    p.add_argument("--data-root", type=str, default=os.path.expanduser("~/ai_homework/data/VOCdevkit/VOC2007"))
    p.add_argument("--out-dir", type=str, default="outputs/exp")
    p.add_argument("--prob", type=float, default=0.5, help="ratio of known labels; >=1 means full labels")
    p.add_argument("--proto-method", type=str, default="kmeans", choices=["kmeans", "gmm"])
    p.add_argument("--proto-num", type=int, default=3)
    p.add_argument("--proto-interval", type=int, default=1)
    p.add_argument("--use-supcon", action="store_true")
    p.add_argument("--supcon-weight", type=float, default=0.1)
    p.add_argument("--supcon-temp", type=float, default=0.1)
    p.add_argument("--ilrb-weight", type=float, default=0.5)
    p.add_argument("--plrb-weight", type=float, default=0.2)
    p.add_argument("--plrb-subsample", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--feat-dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_targets = [], []
    for img, target, _ in loader:
        img = img.to(device, non_blocking=True)
        logits = model(img)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(target.numpy())
    probs = np.concatenate(all_probs, 0)
    targets = np.concatenate(all_targets, 0).astype(np.int64)
    return compute_metrics(probs, targets), probs, targets


@torch.no_grad()
def collect_positive_features(model, loader, labels_all, known_mask, num_classes, feat_dim, device):
    """Collect class-wise semantic representations for known-positive labels."""
    model.eval()
    feats = [[] for _ in range(num_classes)]
    labels_all = labels_all.numpy()
    mask = known_mask.numpy()
    for img, _, idx in loader:
        img = img.to(device, non_blocking=True)
        _, s, _ = model(img, return_aux=True)
        s = s.cpu().numpy()
        idx = idx.numpy()
        for b_i, sample_idx in enumerate(idx):
            for c in range(num_classes):
                if mask[sample_idx, c] > 0.5 and labels_all[sample_idx, c] > 0.5:
                    feats[c].append(s[b_i, c])
    return [np.stack(f, 0) if len(f) > 0 else np.zeros((0, feat_dim), dtype=np.float32) for f in feats]


def fit_bank(model, loader, train_labels, known_mask, args, device):
    class_feats = collect_positive_features(
        model, loader, train_labels, known_mask, len(VOC_CLASSES), args.feat_dim, device
    )
    bank = PrototypeBank(len(VOC_CLASSES), args.feat_dim, args.proto_num, args.proto_method, args.seed)
    bank.fit(class_feats)
    return bank


def save_bank_details(bank, path):
    payload = {}
    for c, cov in bank.covariances.items():
        payload["cov_%d" % c] = cov
        payload["weight_%d" % c] = bank.weights[c]
    np.savez_compressed(path, **payload)


def train_one_epoch(model, loader, optimizer, epoch, known_mask, bank, args, device, gen):
    model.train()
    meters = {k: AverageMeter() for k in ["loss", "bce", "ilrb", "plrb", "supcon"]}
    bank_means = torch.from_numpy(bank.means).to(device) if bank is not None else None
    bank_valid = bank.valid if bank is not None else None
    partial = args.prob < 1.0

    for step, (img, labels, idx) in enumerate(loader):
        img = img.to(device, non_blocking=True)
        labels = labels.to(device)
        known = known_mask[idx].to(device)
        logits, s, z = model(img, return_aux=True)

        l_bce = partial_bce(logits, labels, known)
        loss = l_bce
        meter_vals = {"bce": l_bce.item(), "ilrb": 0.0, "plrb": 0.0, "supcon": 0.0}

        if partial and args.ilrb_weight > 0 and img.size(0) > 1:
            perm = torch.randperm(img.size(0), device=device, generator=gen)
            l_ilrb = ilrb_loss(model, s, labels, known, perm)
            loss = loss + args.ilrb_weight * l_ilrb
            meter_vals["ilrb"] = l_ilrb.item()

        if partial and args.plrb_weight > 0 and bank is not None and bank.valid.any():
            l_plrb = plrb_loss(model, s, known, bank_means, bank_valid, args.plrb_subsample, gen)
            loss = loss + args.plrb_weight * l_plrb
            meter_vals["plrb"] = l_plrb.item()

        if partial and args.use_supcon:
            l_sup = partial_supcon_loss(z, labels, known, args.supcon_temp)
            loss = loss + args.supcon_weight * l_sup
            meter_vals["supcon"] = l_sup.item()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        meters["loss"].update(loss.item())
        for k, v in meter_vals.items():
            meters[k].update(v)
    return {k: round(m.avg, 5) for k, m in meters.items()}


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    save_json(vars(args), os.path.join(out_dir, "args.json"))

    train_ds = VOC2007MultiLabel(args.data_root, "trainval", build_transforms(train=True))
    test_ds = VOC2007MultiLabel(args.data_root, "test", build_transforms(train=False))
    proto_ds = VOC2007MultiLabel(args.data_root, "trainval", build_transforms(train=False))

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=True, drop_last=(args.prob < 1.0), generator=g)
    proto_loader = DataLoader(proto_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                             pin_memory=True)

    model = SARBModel(len(VOC_CLASSES), feat_dim=args.feat_dim, dropout=args.dropout,
                      pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.trainable_parameter_groups(args.lr_backbone, args.lr_head, args.weight_decay),
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # pre-sample a fixed partial-label mask for each epoch (reproducible)
    masks = [sample_partial_mask(train_ds.targets, args.prob, args.seed, e) for e in range(args.epochs)]
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    history_path = os.path.join(out_dir, "history.jsonl")
    if os.path.exists(history_path):
        os.remove(history_path)

    bank = None
    best_map, best_epoch = -1.0, -1
    print(f"[config] prob={args.prob} proto={args.proto_method} K={args.proto_num} supcon={args.use_supcon} "
          f"epochs={args.epochs} bs={args.batch_size} seed={args.seed} device={device}", flush=True)
    t_start = time.time()
    for epoch in range(args.epochs):
        t0 = time.time()
        epoch_known = masks[epoch]
        train_stats = train_one_epoch(model, train_loader, optimizer, epoch, epoch_known, bank, args, device, gen)
        t_train = time.time() - t0

        metrics, _, _ = evaluate(model, test_loader, device)
        scheduler.step()
        t_eval = time.time() - t0 - t_train

        # refit prototypes for the next epoch using the next epoch's known mask
        t_proto = 0.0
        if args.prob < 1.0 and epoch + 1 < args.epochs and (epoch + 1) % args.proto_interval == 0:
            tp = time.time()
            bank = fit_bank(model, proto_loader, train_ds.targets, masks[epoch + 1], args, device)
            t_proto = time.time() - tp

        rec = {"epoch": epoch + 1, "train": train_stats, "test_mAP": metrics["mAP"], "test": metrics,
               "alpha": round(float(model.alpha.item()), 4), "beta": round(float(model.beta.item()), 4),
               "t_train": round(t_train, 1), "t_eval": round(t_eval, 1), "t_proto": round(t_proto, 1)}
        append_jsonl(rec, history_path)
        print(f"[epoch {epoch + 1:02d}/{args.epochs}] loss={train_stats['loss']:.4f} bce={train_stats['bce']:.4f} "
              f"ilrb={train_stats['ilrb']:.4f} plrb={train_stats['plrb']:.4f} supcon={train_stats['supcon']:.4f} "
              f"| test mAP={metrics['mAP']:.4f} OF1={metrics['OF1']:.4f} CF1={metrics['CF1']:.4f} "
              f"| alpha={rec['alpha']:.3f} beta={rec['beta']:.3f} | {t_train:.0f}s+{t_eval:.0f}s+{t_proto:.0f}s",
              flush=True)

        if metrics["mAP"] > best_map:
            best_map, best_epoch = metrics["mAP"], epoch + 1
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch + 1,
                        "metrics": metrics}, os.path.join(out_dir, "best.pth"))

    # fit final prototype bank with the best model and save for analysis / demo
    ckpt = torch.load(os.path.join(out_dir, "best.pth"), map_location=device)
    model.load_state_dict(ckpt["model"])
    best_metrics, best_probs, best_targets = evaluate(model, test_loader, device)
    np.save(os.path.join(out_dir, "test_probs.npy"), best_probs)
    np.save(os.path.join(out_dir, "test_targets.npy"), best_targets)

    if args.prob < 1.0:
        final_mask = sample_partial_mask(train_ds.targets, args.prob, args.seed, 0)
        bank = fit_bank(model, proto_loader, train_ds.targets, final_mask, args, device)
        bank.save(os.path.join(out_dir, "best_bank.npz"))
        if args.proto_method == "gmm":
            save_bank_details(bank, os.path.join(out_dir, "best_gmm_details.npz"))

    summary = {
        "args": vars(args),
        "best_epoch": best_epoch,
        "best_test_metrics": best_metrics,
        "total_time_min": round((time.time() - t_start) / 60, 2),
    }
    save_json(summary, os.path.join(out_dir, "summary.json"))
    print(f"[done] best_epoch={best_epoch} mAP={best_metrics['mAP']:.4f} OF1={best_metrics['OF1']:.4f} "
          f"CF1={best_metrics['CF1']:.4f} total={summary['total_time_min']}min", flush=True)


if __name__ == "__main__":
    main()
