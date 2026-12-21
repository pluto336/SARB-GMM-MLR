"""Run the full VOC2007 partial-label experiment grid on the training server.

Usage:
    python scripts/run_experiments.py --out-root outputs --gpu 3 --workers 2
Each run writes its own log to <out_root>/<name>/train.log and skips runs
that already have a summary.json.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METHODS = {
    "km": ["--proto-method", "kmeans"],
    "gmm": ["--proto-method", "gmm"],
    "kmsc": ["--proto-method", "kmeans", "--use-supcon"],
    "gmmsc": ["--proto-method", "gmm", "--use-supcon"],
}
RATIOS = [0.1, 0.3, 0.5]


def build_jobs(out_root):
    jobs = []
    for ratio in RATIOS:
        for name, extra in METHODS.items():
            tag = "%s_p%02d" % (name, int(round(ratio * 100)))
            jobs.append((tag, ["--prob", str(ratio)] + extra))
    jobs.append(("full_p100", ["--prob", "1.0", "--proto-method", "kmeans"]))
    result = []
    for tag, extra in jobs:
        out_dir = os.path.join(out_root, tag)
        cmd = [sys.executable, os.path.join(ROOT, "train.py"), "--out-dir", out_dir,
               "--epochs", "20", "--batch-size", "64", "--seed", "42"] + extra
        result.append((tag, out_dir, cmd))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default=os.path.join(ROOT, "outputs"))
    p.add_argument("--gpu", default="3")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--only", default="", help="comma separated tags to run")
    args = p.parse_args()
    os.makedirs(args.out_root, exist_ok=True)
    jobs = build_jobs(args.out_root)
    if args.only:
        keep = set(args.only.split(","))
        jobs = [j for j in jobs if j[0] in keep]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "4"

    pending = [j for j in jobs if not os.path.exists(os.path.join(j[1], "summary.json"))]
    running = []
    for tag, out_dir, cmd in pending:
        while len(running) >= args.workers:
            finished = []
            for proc, t in running:
                if proc.poll() is not None:
                    finished.append((proc, t))
            if not finished:
                import time
                time.sleep(5)
                continue
            for proc, t in finished:
                running.remove((proc, t))
                print("[%s] finished rc=%s" % (t, proc.returncode), flush=True)
        os.makedirs(out_dir, exist_ok=True)
        log = open(os.path.join(out_dir, "train.log"), "w")
        print("[%s] start" % tag, flush=True)
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        running.append((proc, tag))

    while running:
        finished = []
        for proc, t in running:
            if proc.poll() is not None:
                finished.append((proc, t))
        for proc, t in finished:
            running.remove((proc, t))
            print("[%s] finished rc=%s" % (t, proc.returncode), flush=True)
        if running:
            import time
            time.sleep(5)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
