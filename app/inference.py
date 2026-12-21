import os
import sys
import time

import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.dataset import VOC_CLASSES, build_transforms  # noqa: E402
from src.models import SARBModel  # noqa: E402


class Predictor:
    def __init__(self, ckpt_path, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        args = ckpt["args"]
        self.model = SARBModel(
            len(VOC_CLASSES),
            feat_dim=args.get("feat_dim", 512),
            dropout=args.get("dropout", 0.3),
            pretrained=False,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.transform = build_transforms(train=False)
        self.classes = VOC_CLASSES
        self.meta = {
            "epoch": ckpt.get("epoch"),
            "metrics": ckpt.get("metrics", {}),
            "prob": args.get("prob"),
            "proto_method": args.get("proto_method"),
            "use_supcon": args.get("use_supcon"),
        }

    @torch.no_grad()
    def predict(self, image, threshold=0.5, topk=20):
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")
        t0 = time.time()
        x = self.transform(image).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = torch.sigmoid(logits)[0].cpu().tolist()
        elapsed_ms = (time.time() - t0) * 1000
        items = [{"label": c, "prob": round(float(p), 4)} for c, p in zip(self.classes, probs)]
        items.sort(key=lambda d: d["prob"], reverse=True)
        detected = [d for d in items if d["prob"] >= threshold]
        return {
            "predictions": items[:topk],
            "detected": detected,
            "threshold": threshold,
            "inference_ms": round(elapsed_ms, 1),
            "device": str(self.device),
            "model_meta": self.meta,
        }
