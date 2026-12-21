"""Measure end-to-end single-image inference latency on GPU / CPU (saved to results/latency.json)."""
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from PIL import Image  # noqa: E402
from inference import Predictor  # noqa: E402

CKPT = os.path.join(ROOT, "checkpoints", "best.pth")
IMG_DIR = os.path.join(ROOT, "app", "static", "data", "samples")


def bench(device, warmup=5, runs=20):
    predictor = Predictor(CKPT, device=device)
    files = sorted(f for f in os.listdir(IMG_DIR) if f.endswith(".jpg"))
    images = [Image.open(os.path.join(IMG_DIR, f)).convert("RGB") for f in files]
    for i in range(warmup):
        predictor.predict(images[i % len(images)])
    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        predictor.predict(images[i % len(images)])
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return sum(times) / len(times), times[len(times) // 2]


def main():
    gpu_ms, gpu_med = bench("cuda", warmup=8, runs=30)
    cpu_ms, cpu_med = bench("cpu", warmup=3, runs=10)
    import torch
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    out = {
        "device_name": device_name,
        "gpu_ms": round(gpu_ms, 1),
        "gpu_median_ms": round(gpu_med, 1),
        "cpu_ms": round(cpu_ms, 1),
        "cpu_median_ms": round(cpu_med, 1),
        "runs_gpu": 30,
        "runs_cpu": 10,
    }
    path = os.path.join(ROOT, "results", "latency.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(out)


if __name__ == "__main__":
    main()
