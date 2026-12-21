import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import VOC2007MultiLabel, build_transforms, VOC_CLASSES
from src.models import SARBModel
from src.utils import save_json
from train import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.path.expanduser("~/ai_homework/data/VOCdevkit/VOC2007"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    model_args = ckpt["args"]
    model = SARBModel(len(VOC_CLASSES), feat_dim=model_args["feat_dim"], dropout=model_args["dropout"],
                      pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    test_ds = VOC2007MultiLabel(args.data_root, "test", build_transforms(train=False))
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    metrics, probs, targets = evaluate(model, loader, device)
    print(metrics)
    if args.out:
        save_json(metrics, args.out)
    return metrics


if __name__ == "__main__":
    main()
